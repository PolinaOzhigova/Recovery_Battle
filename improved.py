"""Improved pixel-only DQN for Robot Outpost.

Built on the competition's CleanRL-based train.py. Each component can be toggled for ablations:
  * encoder: "nature" (baseline Nature CNN) or "grid" (cell-aligned patch encoder + per-cell Q head)
  * Double DQN, Dueling heads, n-step returns, Huber loss, Prioritized Experience Replay
  * frame modes: single frame, stack of 2 frames, or frame + difference with the previous frame
  * optional resize of the input (e.g. 64-pixel height) for the Nature CNN

The policy only ever sees RGB frames (plus its own frame history). No simulator masks or state are used.
Budget: every environment transition (including warm-up) counts toward --total-steps (<= 100k).
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from env.gym_wrapper import RobotAlienGarden

N_ACTIONS = 101


# ----------------------------------------------------------------------------- preprocessing
def build_input(cur, prev, mode, resize=None):
    """cur/prev: uint8 tensors (B,3,80,160). Returns float network input."""
    cur_f = cur.float() / 255.0
    if mode == "single":
        x = cur_f
    elif mode == "stack":
        x = torch.cat([prev.float() / 255.0, cur_f], 1)
    elif mode == "diff":
        x = torch.cat([cur_f, cur_f - prev.float() / 255.0], 1)
    else:
        raise ValueError(mode)
    if resize is not None:
        x = F.interpolate(x, size=resize, mode="area")
    return x


def in_channels(mode):
    return 3 if mode == "single" else 6


# ----------------------------------------------------------------------------- networks
class NatureQ(nn.Module):
    def __init__(self, cin, dueling, hw=(80, 160)):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.body(torch.zeros(1, cin, *hw)).shape[1]
        self.dueling = dueling
        self.adv = nn.Sequential(nn.Linear(n, 512), nn.ReLU(), nn.Linear(512, N_ACTIONS))
        if dueling:
            self.val = nn.Sequential(nn.Linear(n, 512), nn.ReLU(), nn.Linear(512, 1))

    def forward(self, x):
        h = self.body(x)
        a = self.adv(h)
        if not self.dueling:
            return a
        return self.val(h) + a - a.mean(1, keepdim=True)


class GridQ(nn.Module):
    """Encoder aligned with the 5x5 board (+2 spawn columns) of the 160x80 frame.

    Board crop: rows 7..77, cols 22..148 -> 5 lanes x 7 columns of 14x18 px cells.
    HUD crop:   rows 0..7 (energy dots and time bar).
    Q head: one advantage per (action type, lane, column) for the 100 placement/removal actions
    + one for "wait", matching the env's action order 1 + type*25 + lane*5 + col.
    """

    def __init__(self, cin, dueling, d=64, g=256):
        super().__init__()
        # patch embedding implemented as reshape + Linear (fast on CPU); equivalent to a
        # Conv2d with kernel = stride = one board cell (14x18 px)
        self.cell = nn.Sequential(nn.Linear(cin * 14 * 18, 128), nn.ReLU(), nn.Linear(128, d), nn.ReLU())
        self.hud_patch = nn.Sequential(nn.Linear(cin * 7 * 8, 32), nn.ReLU())
        self.hud = nn.Sequential(nn.Linear(32 * 20, d), nn.ReLU())
        self.pos = nn.Parameter(torch.zeros(1, d, 5, 7))
        self.mix = nn.Sequential(
            nn.Conv2d(2 * d, d, 3, padding=1), nn.ReLU(),
            nn.Conv2d(d, d, 3, padding=1), nn.ReLU())
        self.glob = nn.Sequential(nn.Linear(d * 35 + d, g), nn.ReLU())
        self.cell_head = nn.Sequential(nn.Conv2d(d + g, 128, 1), nn.ReLU(), nn.Conv2d(128, 4, 1))
        self.wait_head = nn.Linear(g, 1)
        self.dueling = dueling
        if dueling:
            self.val = nn.Linear(g, 1)

    def forward(self, x):
        B, C = x.shape[:2]
        board = x[:, :, 7:77, 22:148].reshape(B, C, 5, 14, 7, 18).permute(0, 2, 4, 1, 3, 5)
        cells = self.cell(board.reshape(B, 35, -1))                     # B,35,d
        cells = cells.transpose(1, 2).reshape(B, -1, 5, 7) + self.pos   # B,d,5,7
        top = x[:, :, 0:7, :].reshape(B, C, 7, 20, 8).permute(0, 3, 1, 2, 4).reshape(B, 20, -1)
        hud = self.hud(self.hud_patch(top).flatten(1))                 # B,d
        hb = hud[:, :, None, None].expand(-1, -1, 5, 7)
        cells = self.mix(torch.cat([cells, hb], 1))                     # B,d,5,7
        glob = self.glob(torch.cat([cells.flatten(1), hud], 1))        # B,g
        board = cells[:, :, :, :5]                                     # B,d,5,5
        gb = glob[:, :, None, None].expand(-1, -1, 5, 5)
        cell_adv = self.cell_head(torch.cat([board, gb], 1))           # B,4,5,5
        a = torch.cat([self.wait_head(glob), cell_adv.flatten(1)], 1)  # B,101
        if not self.dueling:
            return a
        return self.val(glob) + a - a.mean(1, keepdim=True)


class Agent(nn.Module):
    """Raw RGB frames in -> Q-values out. Preprocessing is part of the agent."""

    def __init__(self, cfg):
        super().__init__()
        self.mode = cfg["frames"]
        self.resize = tuple(cfg["resize"]) if cfg.get("resize") else None
        cin = in_channels(self.mode)
        if cfg["encoder"] == "nature":
            self.net = NatureQ(cin, cfg["dueling"], self.resize or (80, 160))
        else:
            self.net = GridQ(cin, cfg["dueling"])

    def forward(self, cur, prev):
        return self.net(build_input(cur, prev, self.mode, self.resize))


# ----------------------------------------------------------------------------- replay
class SumTree:
    def __init__(self, n):
        self.n = 1
        while self.n < n:
            self.n *= 2
        self.t = np.zeros(2 * self.n)

    def update(self, idx, val):
        i = idx + self.n
        self.t[i] = val
        i //= 2
        while i >= 1:
            self.t[i] = self.t[2 * i] + self.t[2 * i + 1]
            i //= 2

    def update_many(self, idxs, vals):
        for i, v in zip(idxs, vals):
            self.update(int(i), float(v))

    def find(self, v):
        i = 1
        while i < self.n:
            l = 2 * i
            if v <= self.t[l]:
                i = l
            else:
                v -= self.t[l]
                i = l + 1
        return i - self.n

    def total(self):
        return self.t[1]


class Replay:
    """Stores single frames; stacks (prev, cur) and n-step targets at sample time."""

    def __init__(self, cap, n, gamma, per=False, alpha=0.5):
        self.cap, self.n, self.gamma = cap, n, gamma
        self.obs = np.zeros((cap, 3, 80, 160), np.uint8)
        self.act = np.zeros(cap, np.int64)
        self.rew = np.zeros(cap, np.float32)
        self.done = np.zeros(cap, bool)
        self.first = np.zeros(cap, bool)
        self.T = 0
        self.per, self.alpha = per, alpha
        if per:
            self.tree = SumTree(cap)
            self.maxp = 1.0

    def push(self, obs, a, r, d, first):
        s = self.T % self.cap
        self.obs[s], self.act[s], self.rew[s], self.done[s], self.first[s] = obs, a, r, d, first
        if self.per:
            self.tree.update(s, self.maxp ** self.alpha)
            # newest n slots are not yet sampleable: zero them until their n-step window is complete
            self.tree.update(s, 0.0)
            ready = self.T - self.n
            if ready >= 0:
                self.tree.update(ready % self.cap, self.maxp ** self.alpha)
        self.T += 1

    def _valid_range(self):
        lo = max(0, self.T - self.cap + 1)
        hi = self.T - self.n - 1
        return lo, hi

    def sample(self, b, beta=0.4):
        lo, hi = self._valid_range()
        if self.per:
            tot = self.tree.total()
            seg = tot / b
            slots = []
            for k in range(b):
                for _ in range(20):
                    s = self.tree.find(random.uniform(seg * k, seg * (k + 1)))
                    t = self._slot_to_t(s)
                    if lo <= t <= hi:
                        break
                else:
                    t = random.randint(lo, hi)
                slots.append(t)
            t = np.array(slots)
            pri = self.tree.t[self.tree.n + t % self.cap]
            prob = np.maximum(pri, 1e-8) / tot
            size = hi - lo + 1
            w = (size * prob) ** (-beta)
            w = w / w.max()
        else:
            t = np.random.randint(lo, hi + 1, size=b)
            w = np.ones(b)
        return t, w.astype(np.float32)

    def _slot_to_t(self, s):
        base = (self.T - 1) - ((self.T - 1 - s) % self.cap)
        return base

    def batch(self, t):
        c = self.cap
        cur = self.obs[t % c]
        prev = np.where(self.first[t % c][:, None, None, None], cur, self.obs[(t - 1) % c])
        ret = np.zeros(len(t), np.float32)
        alive = np.ones(len(t), bool)
        for k in range(self.n):
            idx = (t + k) % c
            ret += alive * (self.gamma ** k) * self.rew[idx]
            alive &= ~self.done[idx]
        nxt = self.obs[(t + self.n) % c]
        nprev = self.obs[(t + self.n - 1) % c]
        return cur, prev, self.act[t % c], ret, alive, nxt, nprev

    def update_priorities(self, t, td):
        p = (np.abs(td) + 1e-3)
        self.maxp = max(self.maxp, p.max())
        self.tree.update_many(t % self.cap, p ** self.alpha)


# ----------------------------------------------------------------------------- evaluation
@torch.inference_mode()
def evaluate(agent, seeds):
    env = RobotAlienGarden()
    scores = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        prev = obs
        score = 0
        while True:
            q = agent(torch.as_tensor(obs[None]), torch.as_tensor(prev[None]))
            action = q.argmax().item()
            prev = obs
            obs, reward, terminated, truncated, _ = env.step(action)
            score += reward
            if terminated or truncated:
                scores.append(score)
                break
    return np.array(scores)


# ----------------------------------------------------------------------------- training
DEFAULTS = dict(
    encoder="grid", frames="stack", resize=None, dueling=True, double=True, nstep=3,
    huber=True, per=False, lr=1e-4, gamma=0.99, batch=32, train_every=1, learning_starts=1000,
    buffer=50000, target_every=2000, eps_end=0.02, eps_steps=30000, grad_clip=10.0,
    eval_every=10000,
)


def train(cfg, seed, total_steps, out: Path):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = RobotAlienGarden()
    env.action_space.seed(seed)
    agent = Agent(cfg)
    target = Agent(cfg)
    target.load_state_dict(agent.state_dict())
    opt = torch.optim.Adam(agent.parameters(), lr=cfg["lr"], eps=1.5e-4)
    rb = Replay(cfg["buffer"], cfg["nstep"], cfg["gamma"], per=cfg["per"])
    obs, _ = env.reset(seed=seed)
    prev, first = obs, True
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(cfg, seed=seed, total_steps=total_steps), indent=1))
    best = -1
    t0 = time.time()
    with (out / "training.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("steps", "validation_mean_survival", "validation_win_rate"))
        for step in range(total_steps):
            frac = min(1.0, step / cfg["eps_steps"])
            eps = 1.0 + frac * (cfg["eps_end"] - 1.0)
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = agent(torch.as_tensor(obs[None]), torch.as_tensor(prev[None])).argmax().item()
            nobs, r, term, trunc, _ = env.step(action)
            done = term or trunc
            rb.push(obs, action, r, term, first)
            if done:
                obs, _ = env.reset()
                prev, first = obs, True
            else:
                prev, obs, first = obs, nobs, False
            steps = step + 1
            if steps > cfg["learning_starts"] and steps % cfg["train_every"] == 0:
                beta = 0.4 + 0.6 * steps / total_steps
                idx, wts = rb.sample(cfg["batch"], beta)
                cur, pv, a, ret, alive, nxt, npv = rb.batch(idx)
                cur, pv, nxt, npv = map(torch.as_tensor, (cur, pv, nxt, npv))
                a, ret, alive, wts = (torch.as_tensor(a), torch.as_tensor(ret),
                                      torch.as_tensor(alive).float(), torch.as_tensor(wts))
                with torch.no_grad():
                    tq = target(nxt, npv)
                    if cfg["double"]:
                        na = agent(nxt, npv).argmax(1, keepdim=True)
                        nq = tq.gather(1, na).squeeze(1)
                    else:
                        nq = tq.max(1).values
                    y = ret + (cfg["gamma"] ** cfg["nstep"]) * nq * alive
                q = agent(cur, pv).gather(1, a[:, None]).squeeze(1)
                td = q - y
                if cfg["huber"]:
                    l = F.smooth_l1_loss(q, y, reduction="none")
                else:
                    l = td.pow(2)
                loss = (l * wts).mean()
                opt.zero_grad()
                loss.backward()
                if cfg["grad_clip"]:
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg["grad_clip"])
                opt.step()
                if cfg["per"]:
                    rb.update_priorities(idx, td.detach().numpy())
            if steps % cfg["target_every"] == 0:
                target.load_state_dict(agent.state_dict())
            if steps % cfg["eval_every"] == 0:
                agent.eval()
                sc = evaluate(agent, range(100000, 100050))
                agent.train()
                w.writerow((steps, sc.mean(), (sc == 100).mean()))
                f.flush()
                print(steps, sc.mean(), (sc == 100).mean(), f"{time.time() - t0:.0f}s", flush=True)
                if sc.mean() > best:
                    best = sc.mean()
                    torch.save(agent.state_dict(), out / "best.pt")
    torch.save(agent.state_dict(), out / "checkpoint.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-steps", type=int, choices=range(1, 100001), metavar="1..100000", default=100000)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--set", nargs="*", default=[], help="override config, e.g. encoder=nature per=1")
    args = p.parse_args()
    cfg = dict(DEFAULTS)
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v) if k != "encoder" and k != "frames" else v
    train(cfg, args.seed, args.total_steps, args.output)

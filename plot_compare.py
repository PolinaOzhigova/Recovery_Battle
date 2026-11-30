"""Plot mean +/- std across training seeds for the improved agent vs the Nature CNN DQN baseline."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STEPS = np.arange(10000, 100001, 10000)


def load(pattern, seeds):
    runs = []
    for s in seeds:
        run = np.loadtxt(Path("runs") / pattern.format(seed=s) / "training.csv",
                         delimiter=",", skiprows=1, ndmin=2)
        if not np.array_equal(run[:, 0], STEPS):
            raise SystemExit(f"{pattern.format(seed=s)} has not reached 100k steps")
        runs.append(run[:, 1])
    return np.stack(runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ours", default="final_s{seed}")
    p.add_argument("--base", default="baseline_s{seed}")
    p.add_argument("--label", default="Improved DQN (grid encoder)")
    p.add_argument("--out", default="comparison_seeds123.png")
    args = p.parse_args()
    seeds = (1, 2, 3)
    curves = [(load(args.base, seeds), "DQN · Nature CNN baseline", "#8a8f98"),
              (load(args.ours, seeds), args.label, "#c2410c")]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for vals, label, color in curves:
        mean, std = vals.mean(0), vals.std(0, ddof=1)
        ax.plot(STEPS, mean, color=color, lw=2, marker="o", ms=4,
                label=f"{label} — final {mean[-1]:.1f}")
        ax.fill_between(STEPS, mean - std, mean + std, color=color, alpha=0.18)
        for v in vals:
            ax.plot(STEPS, v, color=color, lw=0.6, alpha=0.35)
    ax.set(xlabel="Training environment steps", ylabel="Mean evaluation return (50 episodes)",
           ylim=(0, 100), xlim=(0, 102000),
           title="Robot Outpost · seeds 1, 2, 3 · mean ± 1 std (thin lines: individual seeds)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")
    fig.savefig(args.out, dpi=160)
    for vals, label, _ in curves:
        print(label, np.round(vals.mean(0), 2).tolist())

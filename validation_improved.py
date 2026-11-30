"""Evaluate an improved-agent checkpoint on the 500 fixed validation episodes (seeds 200000-200499)."""
import argparse
import json
from pathlib import Path

import torch

from improved import DEFAULTS, Agent, evaluate

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--first", type=int, default=200000)
    p.add_argument("--n", type=int, default=500)
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = dict(DEFAULTS, **json.loads((args.checkpoint.parent / "config.json").read_text()))
    agent = Agent(cfg)
    agent.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    agent.eval()
    scores = evaluate(agent, range(args.first, args.first + args.n))
    print(f"Episodes: {len(scores)}")
    print(f"Mean return: {scores.mean():.2f}/100")
    print(f"Wins: {(scores == 100).sum()}/{len(scores)}")

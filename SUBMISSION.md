# Robot Outpost — improved pixel-only DQN

Training seeds 1, 2, 3 · 100,000 env steps per run (warm-up included) · input = raw RGB frames only.

## Results
| | Eval @100k (50 ep, seeds 100000–49), mean of 3 seeds | Validation (500 ep, seeds 200000–499) s1 / s2 / s3 | Mean | Wins (of 1500) |
|---|---|---|---|---|
| Nature CNN DQN baseline (train.py) | 41.9 | 41.37 / 40.90 / 43.19 | **41.82** | 0 |
| Ours | 86.3 | 89.25 / 92.67 / 72.95 | **84.96** | 572 |

Plot: `comparison_seeds123.png` (mean ± 1 std across seeds 1,2,3, thin lines = individual seeds).

## Method (`improved.py`, final config = defaults + `train_every=2 per=true`)
- **Grid-aligned encoder**: board crop split into one patch per cell (5 lanes × 7 columns of 14×18 px, incl. spawn zone), patch-embedded with linear layers, plus a HUD strip encoder (energy dots, time bar); 2 conv layers mix cells over the grid.
- **Per-cell Q head**: 4 advantages (generator / shooter / blocker / remove) per board cell + "wait", matching the env's action order.
- Double DQN, Dueling, 3-step returns, Huber loss, grad clip 10, Adam lr 1e-4.
- Prioritized Experience Replay (α=0.5, β 0.4→1), buffer 50k, batch 32, one update every 2 env steps, target sync every 2k steps.
- Input: stack of current + previous frame (episode start: frame repeated). ε 1→0.02 over 30k steps.

## Ablations (seed 1 only, 500-episode validation)
| Variant | Validation |
|---|---|
| Baseline | 41.37 (0 wins) |
| Grid + Double/Dueling/3-step, 2-frame stack (A) | 80.92 (34 wins) |
| A with frame + difference instead of stack (C) | 79.08 (15 wins) |
| A + PER (final) | 89.25 (221 wins) |

Not tested for compute reasons (2 CPU cores, no GPU): 64-pixel input, Noisy/IQN/FQF, recurrent (DRQN/R2D2). Distributed methods (Ape-X, R2D2, Agent57) don't fit a 100k-step single-env budget.

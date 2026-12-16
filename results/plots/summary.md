| Experiment | default | heavy_3x | light_0.3x | slippery_0.3x | grippy_2x | noisy | combined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| push_base | 0.66 ± 0.00 | 0.80 ± 0.00 | 0.18 ± 0.00 | 0.32 ± 0.00 | 0.58 ± 0.00 | 0.06 ± 0.00 | 0.08 ± 0.00 |
| push_dr_all | 0.04 ± 0.00 | 0.04 ± 0.00 | 0.02 ± 0.00 | 0.04 ± 0.00 | 0.04 ± 0.00 | 0.04 ± 0.00 | 0.04 ± 0.00 |

Success rate on each test condition, mean ± std over seeds (one seed per
config here, so every std is 0.00 by construction). 50 episodes per
condition, final checkpoint. The table above is written by
`python -m scripts.plot --prefix push`; re-running it overwrites this file.

## Setup

| | |
| --- | --- |
| Machine | MacBook Pro (Mac17,2), Apple M5 (10 cores: 4 performance, 6 efficiency), 16 GB, macOS 26.4 |
| Device | CPU (`--device cpu` for own SAC on FetchReach; FetchPush via `run_all` and SB3 use `device: auto`, which is CPU on this Mac) |
| Python | 3.9.6 |
| Packages | torch 2.8.0, gymnasium 1.1.1, gymnasium-robotics 1.3.1, mujoco 3.1.6, stable-baselines3 2.7.1, numpy 2.0.2, matplotlib 3.9.4 |
| Code | git commit `74fd943` (includes the env reset fix in `envs/fetch.py`; the runs used this exact code, before it was committed) |
| Environments | FetchReach-v3, FetchPush-v3 |
| Threads | 3 torch threads per run |

| Run | Config | Steps | Seeds | Eval during training | Final test eval | Wall-clock time |
| --- | --- | --- | --- | --- | --- | --- |
| FetchReach, own SAC | configs/reach.yaml | 30,000 | 0, 1 | 20 episodes every 2,500 steps | none | 179 s, 178 s |
| FetchReach, SB3 SAC+HER | configs/reach.yaml | 30,000 | 0, 1 | 20 episodes every 2,500 steps | none | 232 s, 232 s |
| FetchPush, push_base | configs/push_base.yaml, `--total-steps 540000` | 540,000 | 0 | 20 episodes every 20,000 steps | 50 episodes x 7 conditions | 61.56 min |
| FetchPush, push_dr_all | configs/push_dr_all.yaml, `--total-steps 540000` | 540,000 | 0 | 20 episodes every 20,000 steps | 50 episodes x 7 conditions | 61.34 min |

Wall-clock times: FetchReach from `results/_logs/reach_runner.log` (whole process);
FetchPush from the `minutes` column of the last row of `progress.csv` (training loop).
The two FetchPush runs ran in parallel (started 2026-12-16 13:38); the four FetchReach
runs ran one after another alongside them (13:38 to 13:52).

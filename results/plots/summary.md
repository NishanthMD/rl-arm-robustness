# FetchPush results

## Mean ± std over 3 seeds

| Trained with | default | heavy_3x | light_0.3x | slippery_0.3x | grippy_2x | noisy | combined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| push_baseline | 0.67 ± 0.37 | 0.67 ± 0.39 | 0.69 ± 0.41 | 0.25 ± 0.12 | 0.58 ± 0.33 | 0.13 ± 0.12 | 0.06 ± 0.07 |
| push_dr_mass | 0.97 ± 0.02 | 0.95 ± 0.04 | 0.98 ± 0.03 | 0.37 ± 0.11 | 0.77 ± 0.13 | 0.23 ± 0.05 | 0.16 ± 0.07 |
| push_dr_friction | 0.97 ± 0.02 | 0.97 ± 0.02 | 1.00 ± 0.00 | 0.54 ± 0.09 | 0.83 ± 0.09 | 0.23 ± 0.05 | 0.16 ± 0.08 |
| push_dr_noise | 0.63 ± 0.42 | 0.64 ± 0.43 | 0.68 ± 0.45 | 0.19 ± 0.12 | 0.55 ± 0.38 | 0.60 ± 0.41 | 0.42 ± 0.25 |
| push_dr_all | 0.65 ± 0.45 | 0.67 ± 0.46 | 0.67 ± 0.46 | 0.28 ± 0.18 | 0.59 ± 0.37 | 0.66 ± 0.45 | 0.49 ± 0.33 |

Success rate on each test condition: 50 episodes per condition and seed, final
checkpoint. Std is the population std over the 3 seeds. `python -m scripts.plot
--prefix push` writes this table and overwrites this whole file.

## Every seed

| Trained with | Seed | default | heavy_3x | light_0.3x | slippery_0.3x | grippy_2x | noisy | combined |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| push_baseline | 0 | 0.98 | 0.98 | 1.00 | 0.38 | 0.92 | 0.30 | 0.16 |
| push_baseline | 1 | 0.88 | 0.90 | 0.96 | 0.28 | 0.68 | 0.06 | 0.00 |
| push_baseline | 2 | 0.14 | 0.12 | 0.12 | 0.08 | 0.14 | 0.04 | 0.02 |
| push_dr_mass | 0 | 0.98 | 0.92 | 1.00 | 0.24 | 0.72 | 0.20 | 0.10 |
| push_dr_mass | 1 | 0.94 | 0.92 | 0.94 | 0.36 | 0.64 | 0.18 | 0.12 |
| push_dr_mass | 2 | 1.00 | 1.00 | 1.00 | 0.50 | 0.94 | 0.30 | 0.26 |
| push_dr_friction | 0 | 0.94 | 0.94 | 1.00 | 0.46 | 0.86 | 0.18 | 0.22 |
| push_dr_friction | 1 | 1.00 | 1.00 | 1.00 | 0.66 | 0.92 | 0.20 | 0.22 |
| push_dr_friction | 2 | 0.98 | 0.98 | 1.00 | 0.50 | 0.70 | 0.30 | 0.04 |
| push_dr_noise | 0 | 0.88 | 0.90 | 1.00 | 0.22 | 0.68 | 0.82 | 0.60 |
| push_dr_noise | 1 | 0.98 | 0.98 | 1.00 | 0.32 | 0.94 | 0.96 | 0.60 |
| push_dr_noise | 2 | 0.04 | 0.04 | 0.04 | 0.04 | 0.04 | 0.02 | 0.06 |
| push_dr_all | 0 | 0.96 | 1.00 | 1.00 | 0.40 | 0.86 | 0.98 | 0.72 |
| push_dr_all | 1 | 0.98 | 1.00 | 1.00 | 0.42 | 0.84 | 0.98 | 0.72 |
| push_dr_all | 2 | 0.02 | 0.02 | 0.02 | 0.02 | 0.06 | 0.02 | 0.02 |

## Training

| Trained with | Seed | First eval ≥ 0.50 (step) | Final eval (1,000,000 steps) | Training time (min) |
| --- | --- | --- | --- | --- |
| push_baseline | 0 | 500,000 | 0.95 | 132.19 |
| push_baseline | 1 | 880,000 | 0.80 | 133.22 |
| push_baseline | 2 | never | 0.10 | 133.12 |
| push_dr_mass | 0 | 800,000 | 0.95 | 132.47 |
| push_dr_mass | 1 | 760,000 | 1.00 | 132.37 |
| push_dr_mass | 2 | 360,000 | 1.00 | 132.49 |
| push_dr_friction | 0 | 760,000 | 0.95 | 130.25 |
| push_dr_friction | 1 | 420,000 | 1.00 | 130.7 |
| push_dr_friction | 2 | 400,000 | 1.00 | 130.91 |
| push_dr_noise | 0 | 920,000 | 0.85 | 134.43 |
| push_dr_noise | 1 | 520,000 | 1.00 | 134.9 |
| push_dr_noise | 2 | never | 0.05 | 133.8 |
| push_dr_all | 0 | 540,000 | 0.95 | 133.7 |
| push_dr_all | 1 | 440,000 | 0.95 | 133.52 |
| push_dr_all | 2 | never | 0.05 | 133.08 |

Evals during training use 20 episodes on default physics for every setup.

## Setup

| | |
| --- | --- |
| Machine | MacBook Pro (Mac17,2), Apple M5 (10 cores: 4 performance, 6 efficiency), 16 GB, macOS 26.4 |
| Device | CPU (`--device cpu` for own SAC on FetchReach; FetchPush via `run_all` and SB3 use `device: auto`, which is CPU on this Mac) |
| Python | 3.9.6 |
| Packages | torch 2.8.0, gymnasium 1.1.1, gymnasium-robotics 1.3.1, mujoco 3.1.6, stable-baselines3 2.7.1, numpy 2.0.2, matplotlib 3.9.4 |
| Code | FetchPush training: `8a5c4ac` for push_baseline, push_dr_friction and push_dr_noise; `3e770d3` (object inertia fix) for push_dr_mass and push_dr_all. FetchPush tests: `3e770d3` for all 15 runs. FetchReach: `74fd943` (run before it was committed). All include the env reset fix in `envs/fetch.py` |
| Environments | FetchReach-v3, FetchPush-v3 |
| Threads | 3 torch threads per run |

| Run | Config | Steps | Seeds | Eval during training | Final test eval | Wall-clock time |
| --- | --- | --- | --- | --- | --- | --- |
| FetchReach, own SAC | configs/reach.yaml | 30,000 | 0, 1 | 20 episodes every 2,500 steps | none | 179 s, 178 s |
| FetchReach, SB3 SAC+HER | configs/reach.yaml | 30,000 | 0, 1 | 20 episodes every 2,500 steps | none | 232 s, 232 s |
| FetchPush, 5 setups | configs/push_baseline.yaml, push_dr_mass.yaml, push_dr_friction.yaml, push_dr_noise.yaml, push_dr_all.yaml | 1,000,000 | 0, 1, 2 | 20 episodes every 20,000 steps, default physics | 50 episodes x 7 conditions | 130 to 135 min per run (table above) |

Wall-clock times: FetchReach from `results/_logs/reach_runner.log` (whole process);
FetchPush from the `minutes` column of the last row of `progress.csv` (training loop).
The FetchReach runs are from 2026-12-16. The FetchPush runs ran 3 at a time:
push_baseline, push_dr_friction and push_dr_noise on 2026-12-24, push_dr_mass and
push_dr_all on 2026-12-25. All 15 were tested on 2026-12-25.

The inertia fix changes nothing at mass x1, so the three setups that never vary the
mass did not need retraining. Their scores on default, slippery, grippy and noisy
are the same with and without it.

# Robust robot-arm manipulation with SAC + HER

A simulated Fetch robot arm learns to reach and push objects using Soft Actor-Critic with Hindsight Experience Replay, written from scratch in PyTorch. The research question: **does randomizing physics during training keep the agent successful on physics it has never seen?**

Everything runs in MuJoCo simulation, with no hardware needed.

## Setup (Mac or Linux)

```bash
cd ~/Documents/rl-arm-robustness
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests          # HER buffer, normalizer and physics tests
python -m scripts.check_setup      # envs, randomization, agent, rendering
```

## See the arm

Training runs without a window so it's fast. To watch the arm in a live 3D window:

```bash
python -m scripts.watch --env FetchPush                       # untrained, random moves
python -m scripts.watch --run results/reach_baseline/seed0    # after training FetchReach
```

## Step 1: FetchReach (minutes)

```bash
python -m scripts.train --config configs/reach.yaml --seed 0
python -m scripts.record_video --run results/reach_baseline/seed0 --out videos/reach.gif
```

Eval success should climb toward 1.0. If it doesn't, compare with the trusted library version:

```bash
python -m scripts.sb3_baseline --config configs/reach.yaml --seed 0
python -m scripts.plot --prefix ""
```

## Step 2: FetchPush baseline (hours)

Check speed first: run for a few minutes and read `steps/s` in the output.

```bash
python -m scripts.train --config configs/push_baseline.yaml --seed 0
```

Time per run ≈ 1,000,000 / steps_per_sec seconds. If that's too long, pass `--total-steps 500000`.

## Step 3: The robustness study

| Experiment | Trained on |
| --- | --- |
| `push_baseline` | default physics |
| `push_dr_mass` | object mass ×0.5–2.0 |
| `push_dr_friction` | friction ×0.5–1.5 |
| `push_dr_noise` | action noise 0.05, observation noise 5 mm |
| `push_dr_all` | all of the above |

All agents are tested on conditions outside these ranges (`envs/fetch.py`, `TEST_CONDITIONS`): 3× and 0.3× mass, 0.3× and 2× friction, double noise, and a combined case.

```bash
python -m scripts.run_all --jobs 2                 # 5 setups x 5 seeds; skips finished runs
python -m scripts.evaluate --runs "results/push_*/seed*" --episodes 50
python -m scripts.plot --prefix push
python -m scripts.record_video --run results/push_dr_all/seed0 --condition heavy_3x
```

Outputs: `results/plots/learning_curves_push.png`, `results/plots/robustness.png`, `results/plots/summary.md`.

To save time: `--seeds 0 1 2` and/or `--configs configs/push_baseline.yaml configs/push_dr_all.yaml`.

## Results

FetchReach was run on 16 Dec 2026 and FetchPush on 24 and 25 Dec 2026 (MacBook Pro with Apple M5, CPU only). Full setup, versions and run times are in [results/plots/summary.md](results/plots/summary.md).

**Two environment fixes**, both in `envs/fetch.py`. All results below use them.

- **Reset:** gymnasium-robotics 1.3.0/1.3.1 do not restore the robot's initial joint positions or mocap target on reset, so the gripper starts away from where goals are sampled. The wrapper restores them, as 1.2.x did.
- **Object mass (correction, 25 Dec 2026):** the randomization wrapper changed the object's weight, but MuJoCo kept using its old inertia, so a light block slid about 3 times too far and a heavy one stopped too early. FetchPush results published here before this fix were wrong for heavy_3x, light_0.3x and combined, and for everything trained with varied mass. After the fix, `push_dr_mass` and `push_dr_all` were retrained and all 15 runs were tested again. The earlier finding that no policy could handle a light object came from this bug. `tests/test_physics.py` now checks the physics.

### FetchReach: own SAC vs Stable-Baselines3

![FetchReach learning curves](results/plots/learning_curves_reach.png)

2 seeds each, 30,000 steps, 20 eval episodes per point. Own SAC: eval success 1.00 on both seeds at every evaluation, from 2,500 to 30,000 steps. SB3: 0.00 on both seeds at 2,500 steps and 1.00 on both from 7,500 steps on, except seed 0 at 17,500 steps (0.00). Both end at 1.00 on both seeds.

### FetchPush learning curves

![FetchPush learning curves](results/plots/learning_curves_push.png)

5 setups, 3 seeds each, 1,000,000 steps, 20 eval episodes per point on default physics. Success at the final evaluation:

| Trained with | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| push_baseline | 0.95 | 0.80 | 0.10 |
| push_dr_mass | 0.95 | 1.00 | 1.00 |
| push_dr_friction | 0.95 | 1.00 | 1.00 |
| push_dr_noise | 0.85 | 1.00 | 0.05 |
| push_dr_all | 0.95 | 0.95 | 0.05 |

Results depend strongly on the seed. All three seeds of push_dr_mass and push_dr_friction ended at 0.95 or higher. Seed 2 of push_baseline, push_dr_noise and push_dr_all ended at 0.10 or lower.

### FetchPush under unseen physics

![Robustness](results/plots/robustness.png)

| Trained with | default | heavy_3x | light_0.3x | slippery_0.3x | grippy_2x | noisy | combined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| push_baseline | 0.67 ± 0.37 | 0.67 ± 0.39 | 0.69 ± 0.41 | 0.25 ± 0.12 | 0.58 ± 0.33 | 0.13 ± 0.12 | 0.06 ± 0.07 |
| push_dr_mass | 0.97 ± 0.02 | 0.95 ± 0.04 | 0.98 ± 0.03 | 0.37 ± 0.11 | 0.77 ± 0.13 | 0.23 ± 0.05 | 0.16 ± 0.07 |
| push_dr_friction | 0.97 ± 0.02 | 0.97 ± 0.02 | 1.00 ± 0.00 | 0.54 ± 0.09 | 0.83 ± 0.09 | 0.23 ± 0.05 | 0.16 ± 0.08 |
| push_dr_noise | 0.63 ± 0.42 | 0.64 ± 0.43 | 0.68 ± 0.45 | 0.19 ± 0.12 | 0.55 ± 0.38 | 0.60 ± 0.41 | 0.42 ± 0.25 |
| push_dr_all | 0.65 ± 0.45 | 0.67 ± 0.46 | 0.67 ± 0.46 | 0.28 ± 0.18 | 0.59 ± 0.37 | 0.66 ± 0.45 | 0.49 ± 0.33 |

Mean ± std over 3 seeds, 50 episodes per condition and seed, final checkpoint. Every seed is listed in [summary.md](results/plots/summary.md). Much of the spread comes from whether a seed learned the task at all.

To separate robustness from failing to learn, the table below keeps only the 12 of 15 runs that reach at least 0.85 on default physics. This cut was chosen after seeing the first set of results. Here the 12 runs score 0.88 or higher and the other 3 score 0.14 or lower.

| Test condition | Group | Runs | Lowest | Highest |
| --- | --- | --- | --- | --- |
| noisy | trained with noise | 4 | 0.82 | 0.98 |
| noisy | trained without noise | 8 | 0.06 | 0.30 |
| combined | trained with noise | 4 | 0.60 | 0.72 |
| combined | trained without noise | 8 | 0.00 | 0.26 |
| slippery_0.3x | trained with varied friction | 5 | 0.40 | 0.66 |
| slippery_0.3x | trained without varied friction | 7 | 0.22 | 0.50 |
| light_0.3x | trained with varied mass | 5 | 0.94 | 1.00 |
| light_0.3x | trained without varied mass | 7 | 0.96 | 1.00 |
| heavy_3x | trained with varied mass | 5 | 0.92 | 1.00 |
| heavy_3x | trained without varied mass | 7 | 0.90 | 1.00 |

Among these 12 runs:

- **Noise:** the 4 runs trained with noise all score higher than the 8 trained without it, on both noisy and combined. For each of those 8, noisy is the lowest score of the five single changes.
- **Low friction:** no run is above 0.66. The 3 push_dr_friction runs score 0.46 to 0.66, but the groups overlap: one push_dr_mass run also reaches 0.50.
- **Light and heavy object:** no run is below 0.90, including those trained without mass changes.

**Limits of these numbers.** Three seeds per setup is few, and the spread between seeds is large, so differences between the means are not strong evidence on their own. The noise comparison rests on 4 runs against 8. Runs that had not learned by 1,000,000 steps may be slow rather than unable to learn. With 50 episodes, one episode is 0.02 of the success rate; learning-curve points use 20 episodes, so one episode is 0.05.

## Code

```
agents/her_buffer.py   HER replay buffer ('future' relabeling) + input normalizer (numpy)
agents/sac.py          goal-conditioned SAC: squashed Gaussian actor, twin critics, auto-tuned alpha
envs/fetch.py          Fetch env builder, physics randomization wrapper, test conditions
scripts/train.py       training loop, evaluation, CSV logging, checkpoints
scripts/evaluate.py    test trained agents on every physics condition
scripts/plot.py        learning curves and robustness bar chart
scripts/watch.py       live 3D window of the arm (random or trained)
scripts/record_video.py  save the arm as MP4/GIF
scripts/run_all.py     run all experiments x seeds in parallel, resumable
scripts/sb3_baseline.py  Stable-Baselines3 SAC+HER for comparison
configs/               one YAML per experiment
```

## Limitations

Simulation only; no real-robot transfer is claimed. Randomization covers object mass, friction and noise, not visual appearance or actuator dynamics.

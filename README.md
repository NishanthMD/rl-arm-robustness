# Robust robot-arm manipulation with SAC + HER

A simulated Fetch robot arm learns to reach and push objects using Soft Actor-Critic with Hindsight Experience Replay, written from scratch in PyTorch. The research question: **does randomizing physics during training keep the agent successful on physics it has never seen?**

Everything runs in MuJoCo simulation, with no hardware needed.

## Setup (Mac or Linux)

```bash
cd ~/Documents/rl-arm-robustness
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests          # HER buffer + normalizer tests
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

A small first set of runs (16 Dec 2026, MacBook Pro with Apple M5, CPU only). Full setup, versions and run times are in [results/plots/summary.md](results/plots/summary.md).

**Environment fix.** gymnasium-robotics 1.3.0/1.3.1 do not restore the robot's initial joint positions or mocap target on reset, so the gripper starts away from where goals are sampled. `envs/fetch.py` restores them, as 1.2.x did. All results below use this fix.

### FetchReach: own SAC vs Stable-Baselines3

![FetchReach learning curves](results/plots/learning_curves_reach.png)

2 seeds each, 30,000 steps, 20 eval episodes per point. Own SAC: eval success 1.00 on both seeds at every evaluation, from 2,500 to 30,000 steps. SB3: 0.00 on both seeds at 2,500 steps and 1.00 on both from 7,500 steps on, except seed 0 at 17,500 steps (0.00). Both end at 1.00 on both seeds.

### FetchPush learning curves

![FetchPush learning curves](results/plots/learning_curves_push.png)

1 seed each, 540,000 steps, 20 eval episodes per point. push_base: 0.05 at every evaluation up to 300,000 steps, then rising to 0.95 at 520,000 and 0.60 at the final evaluation (540,000). push_dr_all: 0.05 at all 27 evaluations. It did not learn within 540,000 steps.

### FetchPush under unseen physics

![Robustness](results/plots/robustness.png)

| Experiment | default | heavy_3x | light_0.3x | slippery_0.3x | grippy_2x | noisy | combined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| push_base | 0.66 ± 0.00 | 0.80 ± 0.00 | 0.18 ± 0.00 | 0.32 ± 0.00 | 0.58 ± 0.00 | 0.06 ± 0.00 | 0.08 ± 0.00 |
| push_dr_all | 0.04 ± 0.00 | 0.04 ± 0.00 | 0.02 ± 0.00 | 0.04 ± 0.00 | 0.04 ± 0.00 | 0.04 ± 0.00 | 0.04 ± 0.00 |

Success rate over 50 episodes per condition, final checkpoint. push_base succeeds in 0.66 of episodes on default physics. It is lower with noise (0.06), in the combined case (0.08), with a light object (0.18), on slippery friction (0.32) and on grippy friction (0.58), and higher with a heavy object (0.80). push_dr_all stays at 0.02 to 0.04 on every condition, which matches its training curve.

**Limits of these numbers.** One seed per FetchPush config, so the ± 0.00 means no spread was measured, not that there is none. 540,000 steps is about half of the configured 1,000,000. With 50 episodes, one episode is 0.02 of the success rate. Learning-curve points use 20 episodes, so one episode is 0.05. These runs cannot say whether physics randomization helps robustness, because push_dr_all never learned the task in this budget.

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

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

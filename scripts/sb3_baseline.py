"""Stable-Baselines3 SAC+HER with the same settings, to check our own SAC
against a trusted implementation. Logs the same progress.csv format to
results/sb3_<name>/seed<seed>/ so scripts.plot can draw both together.

    python -m scripts.sb3_baseline --config configs/reach.yaml --seed 0
    python -m scripts.plot --prefix ""
"""
import argparse
import csv
import time

import yaml
from stable_baselines3 import SAC, HerReplayBuffer

from envs.fetch import make_env
from scripts.common import ROOT, load_config, set_threads


def evaluate(model, env, episodes, seed_offset=10_000):
    wins = 0.0
    for i in range(episodes):
        obs, _ = env.reset(seed=seed_offset + i)
        done, info = False, {}
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        wins += float(info.get("is_success", 0.0))
    return wins / episodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int)
    args = p.parse_args()
    set_threads()

    cfg = load_config(args.config)
    if args.total_steps:
        cfg["total_steps"] = args.total_steps
    cfg["seed"] = args.seed
    name = f"sb3_{cfg['name']}"
    out = ROOT / "results" / name / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "name": name}, f, sort_keys=False)

    a = {"hidden": 256, "layers": 3, "lr": 1e-3, "gamma": 0.95, "tau": 0.05, **cfg.get("agent", {})}
    env = make_env(cfg["env_id"], cfg.get("train_physics"))
    eval_env = make_env(cfg["env_id"], None)
    model = SAC(
        "MultiInputPolicy", env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs={"n_sampled_goal": 4, "goal_selection_strategy": "future"},
        learning_starts=cfg["learning_starts"], batch_size=cfg["batch_size"],
        buffer_size=cfg["buffer_size"], learning_rate=a["lr"], gamma=a["gamma"], tau=a["tau"],
        policy_kwargs={"net_arch": [a["hidden"]] * a["layers"]},
        seed=args.seed, verbose=0,
    )

    start, steps = time.time(), 0
    with open(out / "progress.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "eval_success", "minutes"])
        w.writeheader()
        while steps < cfg["total_steps"]:
            chunk = min(cfg["eval_every"], cfg["total_steps"] - steps)
            model.learn(chunk, reset_num_timesteps=False)
            steps += chunk
            success = evaluate(model, eval_env, cfg["eval_episodes"])
            minutes = (time.time() - start) / 60
            w.writerow({"step": steps, "eval_success": round(success, 4), "minutes": round(minutes, 2)})
            f.flush()
            print(f"[sb3] step {steps:>8} | eval success {success:5.2f} | {minutes:6.1f} min", flush=True)
    model.save(out / "sb3_model")


if __name__ == "__main__":
    main()

"""Train goal-conditioned SAC + HER on a Fetch task.

    python -m scripts.train --config configs/reach.yaml --seed 0

Writes to results/<name>/seed<seed>/:
    config.yaml       the exact config used
    progress.csv      one row per evaluation
    checkpoints/      latest.pt and final.pt
"""
import argparse
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np
import yaml

from agents.her_buffer import HERBuffer
from agents.sac import SACAgent
from envs.fetch import episode_length, make_env, make_reward_fn
from scripts.common import ROOT, evaluate, load_config, pick_device, set_seed, set_threads

FIELDS = ["step", "episodes", "eval_success", "train_success", "critic_loss",
          "actor_loss", "alpha", "q_mean", "entropy", "steps_per_sec", "minutes"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total-steps", type=int, help="override the config")
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. --set name=reach_tau agent.tau=0.005")
    args = p.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        node = cfg
        for k in parents:
            node = node.setdefault(k, {})
        node[last] = yaml.safe_load(value)
    if args.total_steps:
        cfg["total_steps"] = args.total_steps
    cfg["seed"] = args.seed
    out = Path(args.out) if args.out else ROOT / "results" / cfg["name"] / f"seed{args.seed}"
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    set_seed(args.seed)
    set_threads(cfg.get("threads"))
    device = pick_device(args.device or cfg.get("device", "auto"))

    env = make_env(cfg["env_id"], cfg.get("train_physics"))
    eval_env = make_env(cfg["env_id"], None)
    env.action_space.seed(args.seed)
    obs, _ = env.reset(seed=args.seed)

    T = episode_length(env)
    obs_dim = obs["observation"].shape[0]
    goal_dim = obs["desired_goal"].shape[0]
    act_dim = env.action_space.shape[0]

    agent = SACAgent(obs_dim, goal_dim, act_dim, cfg.get("agent"), device=device)
    buffer = HERBuffer(obs_dim, goal_dim, act_dim, T, cfg["buffer_size"],
                       make_reward_fn(env), future_p=cfg["her_future_p"], seed=args.seed)

    print(f"[{cfg['name']} seed {args.seed}] env={env.spec.id} T={T} obs={obs_dim} "
          f"goal={goal_dim} act={act_dim} device={device}")

    total_steps = cfg["total_steps"]
    learning_starts = cfg["learning_starts"]
    updates_per_ep = cfg["gradient_steps_per_episode"]
    next_eval = cfg["eval_every"]

    steps, episodes, start = 0, 0, time.time()
    train_success = deque(maxlen=100)
    last_stats = {}

    log_file = open(out / "progress.csv", "w", newline="")
    writer = csv.DictWriter(log_file, fieldnames=FIELDS)
    writer.writeheader()

    first_episode = True
    while steps < total_steps:
        if not first_episode:
            obs, _ = env.reset()
        first_episode = False

        ep_obs = np.zeros((T + 1, obs_dim), np.float32)
        ep_ag = np.zeros((T + 1, goal_dim), np.float32)
        ep_g = np.zeros((T, goal_dim), np.float32)
        ep_act = np.zeros((T, act_dim), np.float32)
        ep_obs[0], ep_ag[0] = obs["observation"], obs["achieved_goal"]

        info = {}
        for t in range(T):
            if steps < learning_starts:
                a = env.action_space.sample()
            else:
                a = agent.act(obs["observation"], obs["desired_goal"])
            ep_g[t] = obs["desired_goal"]
            ep_act[t] = a
            obs, _, terminated, truncated, info = env.step(a)
            ep_obs[t + 1], ep_ag[t + 1] = obs["observation"], obs["achieved_goal"]
            steps += 1
            if terminated or truncated:
                break
        if t != T - 1:  # never happens on Fetch tasks; skip odd-length episodes
            continue

        episodes += 1
        train_success.append(float(info.get("is_success", 0.0)))
        buffer.store_episode(ep_obs, ep_ag, ep_g, ep_act)
        agent.update_normalizers(ep_obs, np.concatenate([ep_g, ep_ag]))

        if buffer.n_transitions >= learning_starts:
            for _ in range(updates_per_ep):
                last_stats = agent.update(buffer.sample(cfg["batch_size"]))

        if steps >= next_eval or steps >= total_steps:
            next_eval += cfg["eval_every"]
            success = evaluate(agent, eval_env, cfg["eval_episodes"])
            minutes = (time.time() - start) / 60
            row = {
                "step": steps,
                "episodes": episodes,
                "eval_success": round(success, 4),
                "train_success": round(float(np.mean(train_success)), 4),
                **{k: round(last_stats.get(k, float("nan")), 5)
                   for k in ["critic_loss", "actor_loss", "alpha", "q_mean", "entropy"]},
                "steps_per_sec": round(steps / (time.time() - start), 1),
                "minutes": round(minutes, 2),
            }
            writer.writerow(row)
            log_file.flush()
            agent.save(out / "checkpoints" / "latest.pt")
            print(f"step {steps:>8} | eval success {success:5.2f} | train success "
                  f"{row['train_success']:5.2f} | alpha {row['alpha']:.4f} | "
                  f"{row['steps_per_sec']} steps/s | {minutes:6.1f} min", flush=True)

    agent.save(out / "checkpoints" / "final.pt")
    log_file.close()
    print(f"Done. Results in {out}")


if __name__ == "__main__":
    main()

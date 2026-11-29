"""Shared helpers: configs, seeding, device choice, evaluation."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path):
    """Load a YAML config. A 'base' key names another config in the same
    folder to start from; this file's keys override it."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        merged = load_config(path.parent / base)
        merged_agent = {**merged.get("agent", {}), **cfg.pop("agent", {})}
        merged.update(cfg)
        merged["agent"] = merged_agent
        cfg = merged
    return cfg


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name="auto"):
    import torch
    if name != "auto":
        return name
    # Small MLPs run faster on CPU than on Apple's MPS, so only CUDA is used.
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_threads(n=None):
    import torch
    n = n or int(os.environ.get("TORCH_THREADS", 0)) or None
    if n:
        torch.set_num_threads(n)


def run_episode(agent, env, seed=None, deterministic=True, frames=None):
    """Play one episode; return (success, total_reward)."""
    obs, _ = env.reset(seed=seed)
    total, info, done = 0.0, {}, False
    while not done:
        a = agent.act(obs["observation"], obs["desired_goal"], deterministic=deterministic)
        obs, r, terminated, truncated, info = env.step(a)
        total += float(r)
        done = terminated or truncated
        if frames is not None:
            frames.append(env.render())
    return float(info.get("is_success", 0.0)), total


def evaluate(agent, env, episodes, seed_offset=10_000):
    """Success rate over `episodes` deterministic episodes with fixed seeds,
    so every agent sees the same goals."""
    results = [run_episode(agent, env, seed=seed_offset + i)[0] for i in range(episodes)]
    return float(np.mean(results))

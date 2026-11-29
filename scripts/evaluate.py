"""Test trained agents on every physics condition in envs.fetch.TEST_CONDITIONS.

    python -m scripts.evaluate --runs "results/push_*/seed*" --episodes 50

Writes results/eval.csv: experiment, seed, condition, success_rate, episodes.
"""
import argparse
import csv
import glob
from pathlib import Path

import yaml

from agents.sac import SACAgent
from envs.fetch import TEST_CONDITIONS, make_env
from scripts.common import ROOT, evaluate, set_threads


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["results/push_*/seed*"],
                   help="glob patterns of run folders")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--conditions", nargs="+", default=list(TEST_CONDITIONS))
    p.add_argument("--checkpoint", default="final.pt")
    p.add_argument("--out", default=str(ROOT / "results" / "eval.csv"))
    args = p.parse_args()
    set_threads()

    run_dirs = sorted({Path(d) for pat in args.runs for d in glob.glob(str(ROOT / pat))
                       if (Path(d) / "checkpoints" / args.checkpoint).exists()})
    if not run_dirs:
        raise SystemExit(f"No finished runs match {args.runs} (looking for {args.checkpoint})")

    rows = []
    for run in run_dirs:
        with open(run / "config.yaml") as f:
            cfg = yaml.safe_load(f)
        agent = SACAgent.load(run / "checkpoints" / args.checkpoint)
        for cond in args.conditions:
            env = make_env(cfg["env_id"], TEST_CONDITIONS[cond])
            success = evaluate(agent, env, args.episodes)
            env.close()
            rows.append({"experiment": cfg["name"], "seed": cfg["seed"], "condition": cond,
                         "success_rate": round(success, 4), "episodes": args.episodes})
            print(f"{cfg['name']:<16} seed {cfg['seed']}  {cond:<14} {success:5.2f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

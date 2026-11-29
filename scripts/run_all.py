"""Run every experiment x seed, several at a time. Finished runs are skipped,
so you can stop it (Ctrl+C) and start it again later.

    python -m scripts.run_all                         # 5 setups x 5 seeds, 2 at a time
    python -m scripts.run_all --jobs 3 --seeds 0 1 2  # fewer seeds, 3 in parallel
    python -m scripts.run_all --configs configs/push_baseline.yaml configs/push_dr_all.yaml
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.common import ROOT, load_config

DEFAULT_CONFIGS = ["push_baseline", "push_dr_mass", "push_dr_friction",
                   "push_dr_noise", "push_dr_all"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+",
                   default=[f"configs/{c}.yaml" for c in DEFAULT_CONFIGS])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--jobs", type=int, default=2, help="runs at the same time")
    p.add_argument("--total-steps", type=int, help="override every config")
    args = p.parse_args()

    threads = max(1, (os.cpu_count() or 2) // args.jobs)
    jobs = []
    for c in args.configs:
        name = load_config(ROOT / c)["name"]
        for s in args.seeds:
            out = ROOT / "results" / name / f"seed{s}"
            if (out / "checkpoints" / "final.pt").exists():
                print(f"skip {name} seed {s} (already finished)")
                continue
            cmd = [sys.executable, "-m", "scripts.train", "--config", c, "--seed", str(s)]
            if args.total_steps:
                cmd += ["--total-steps", str(args.total_steps)]
            jobs.append((name, s, out, cmd))

    print(f"{len(jobs)} runs to do, {args.jobs} at a time, {threads} threads each")

    def run(job):
        name, s, out, cmd = job
        out.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "TORCH_THREADS": str(threads), "OMP_NUM_THREADS": str(threads)}
        print(f"start {name} seed {s}  (log: {out / 'train.log'})", flush=True)
        with open(out / "train.log", "w") as log:
            code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
        print(f"{'done ' if code == 0 else 'FAILED'} {name} seed {s}", flush=True)
        return code

    with ThreadPoolExecutor(args.jobs) as pool:
        codes = list(pool.map(run, jobs))
    failed = sum(c != 0 for c in codes)
    print(f"All done. {len(codes) - failed} succeeded, {failed} failed.")


if __name__ == "__main__":
    main()

"""Plot learning curves and the robustness comparison.

    python -m scripts.plot

Reads results/<experiment>/seed*/progress.csv and results/eval.csv.
Writes results/plots/learning_curves.png, robustness.png and summary.md.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.common import ROOT  # noqa: E402


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def learning_curves(results, prefix, out):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    found = False
    for exp_dir in sorted(results.iterdir()):
        if not exp_dir.is_dir() or not exp_dir.name.startswith(prefix):
            continue
        runs = [read_csv(p) for p in sorted(exp_dir.glob("seed*/progress.csv"))]
        runs = [r for r in runs if r]
        if not runs:
            continue
        n = min(len(r) for r in runs)  # seeds evaluate at the same steps
        steps = np.array([float(row["step"]) for row in runs[0][:n]])
        succ = np.array([[float(row["eval_success"]) for row in r[:n]] for r in runs])
        mean, std = succ.mean(0), succ.std(0)
        ax.plot(steps, mean, label=f"{exp_dir.name} ({len(runs)} seeds)")
        ax.fill_between(steps, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1), alpha=0.2)
        found = True
    if not found:
        print(f"No progress.csv files for experiments starting with '{prefix}'")
        plt.close(fig)
        return
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Eval success rate")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Learning curves (mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")


def robustness(eval_csv, out_png, out_md):
    rows = read_csv(eval_csv)
    data = defaultdict(list)  # (experiment, condition) -> success rates over seeds
    exps, conds = [], []
    for r in rows:
        data[(r["experiment"], r["condition"])].append(float(r["success_rate"]))
        if r["experiment"] not in exps:
            exps.append(r["experiment"])
        if r["condition"] not in conds:
            conds.append(r["condition"])

    x = np.arange(len(conds))
    width = 0.8 / len(exps)
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(conds)), 4.2))
    for i, e in enumerate(exps):
        means = [np.mean(data[(e, c)]) for c in conds]
        stds = [np.std(data[(e, c)]) for c in conds]
        ax.bar(x + (i - (len(exps) - 1) / 2) * width, means, width, yerr=stds,
               capsize=2, label=e)
    ax.set_xticks(x, conds, rotation=20)
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=min(len(exps), 3))
    ax.set_title("Success under unseen physics (mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_png}")

    lines = ["| Experiment | " + " | ".join(conds) + " |",
             "| --- | " + " | ".join("---" for _ in conds) + " |"]
    for e in exps:
        cells = [f"{np.mean(data[(e, c)]):.2f} ± {np.std(data[(e, c)]):.2f}" for c in conds]
        lines.append(f"| {e} | " + " | ".join(cells) + " |")
    Path(out_md).write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_md}\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="", help="only experiments whose name starts with this")
    args = p.parse_args()
    results = ROOT / "results"
    plots = results / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    learning_curves(results, args.prefix, plots / f"learning_curves{('_' + args.prefix) if args.prefix else ''}.png")
    if (results / "eval.csv").exists():
        robustness(results / "eval.csv", plots / "robustness.png", plots / "summary.md")


if __name__ == "__main__":
    main()

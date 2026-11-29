"""Record a trained agent.

    python -m scripts.record_video --run results/reach_baseline/seed0
    python -m scripts.record_video --run results/push_dr_all/seed0 --condition heavy_3x --out videos/dr_heavy.gif

Use .mp4 (needs imageio-ffmpeg) or .gif.
"""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import yaml

from agents.sac import SACAgent
from envs.fetch import TEST_CONDITIONS, make_env
from scripts.common import ROOT, run_episode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run folder, e.g. results/reach_baseline/seed0")
    p.add_argument("--condition", default="default", choices=list(TEST_CONDITIONS))
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--checkpoint", default="final.pt")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    run = Path(args.run)
    if not run.is_absolute():
        run = ROOT / run
    with open(run / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    ckpt = run / "checkpoints" / args.checkpoint
    if not ckpt.exists():
        ckpt = run / "checkpoints" / "latest.pt"
    agent = SACAgent.load(ckpt)

    env = make_env(cfg["env_id"], TEST_CONDITIONS[args.condition], render_mode="rgb_array")
    frames, results = [], []
    for i in range(args.episodes):
        results.append(run_episode(agent, env, seed=20_000 + i, frames=frames)[0])
    env.close()

    out = Path(args.out) if args.out else ROOT / "videos" / f"{cfg['name']}_seed{cfg['seed']}_{args.condition}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gif":
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames[::2]]
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=80, loop=0)
    else:
        imageio.mimsave(out, frames, fps=25)
    print(f"Success in {sum(results):.0f}/{len(results)} episodes. Saved {out}")


if __name__ == "__main__":
    main()

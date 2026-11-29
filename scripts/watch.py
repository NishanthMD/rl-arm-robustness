"""Open a live 3D window and watch the robot arm.

    python -m scripts.watch --env FetchPush                       # random actions, no training needed
    python -m scripts.watch --run results/reach_baseline/seed0    # a trained agent
    python -m scripts.watch --run results/push_dr_all/seed0 --condition heavy_3x

In the window: drag to rotate the camera, right-drag to move, scroll to zoom.
Close the window or press Ctrl+C in Terminal to stop.
"""
import argparse
import time
from pathlib import Path

import yaml

from envs.fetch import TEST_CONDITIONS, make_env
from scripts.common import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="trained run folder; leave out to watch random actions")
    p.add_argument("--env", default="FetchReach", help="task when no --run is given")
    p.add_argument("--condition", default="default", choices=list(TEST_CONDITIONS))
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--checkpoint", default="final.pt")
    p.add_argument("--speed", type=float, default=1.0, help="2 = twice real time")
    args = p.parse_args()

    agent, env_name = None, args.env
    if args.run:
        from agents.sac import SACAgent
        run = Path(args.run) if Path(args.run).is_absolute() else ROOT / args.run
        with open(run / "config.yaml") as f:
            env_name = yaml.safe_load(f)["env_id"]
        ckpt = run / "checkpoints" / args.checkpoint
        if not ckpt.exists():
            ckpt = run / "checkpoints" / "latest.pt"
        agent = SACAgent.load(ckpt)
        print(f"Loaded {ckpt}")
    else:
        print("No --run given: the arm moves randomly (an untrained robot).")

    env = make_env(env_name, TEST_CONDITIONS[args.condition], render_mode="human")
    dt = env.unwrapped.dt / args.speed
    wins = 0
    try:
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=30_000 + ep)
            done, info = False, {}
            while not done:
                if agent is None:
                    action = env.action_space.sample()
                else:
                    action = agent.act(obs["observation"], obs["desired_goal"], deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                time.sleep(dt)
            success = bool(info.get("is_success", 0))
            wins += success
            print(f"episode {ep + 1}: {'success' if success else 'missed'}")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
    print(f"{wins} successes")


if __name__ == "__main__":
    main()

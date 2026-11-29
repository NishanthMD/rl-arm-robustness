"""Run this first after installing. Checks every piece in about a minute.

    python -m scripts.check_setup
"""
import numpy as np


def ok(msg):
    print(f"  OK  {msg}", flush=True)


def main():
    print("1. Imports")
    import gymnasium
    import mujoco
    import torch
    ok(f"torch {torch.__version__}, gymnasium {gymnasium.__version__}, mujoco {mujoco.__version__}")

    print("2. Environments")
    from envs.fetch import (TEST_CONDITIONS, episode_length, make_env, make_reward_fn,
                            resolve_env_id)
    for name in ["FetchReach", "FetchPush"]:
        env = make_env(name)
        obs, _ = env.reset(seed=0)
        for _ in range(5):
            obs, r, *_ = env.step(env.action_space.sample())
        ok(f"{resolve_env_id(name)}: obs {obs['observation'].shape}, "
           f"goal {obs['desired_goal'].shape}, T={episode_length(env)}")
        env.close()

    print("3. Physics randomization")
    env = make_env("FetchPush", {"mass_scale": [0.5, 2.0], "friction_scale": 2.0})
    m0 = env.unwrapped.model.body_mass[env._obj]
    env.reset(seed=1)
    f = env.unwrapped.model.geom_friction[:, 0] / env._friction0[:, 0]
    assert np.allclose(f[env._friction0[:, 0] > 0], 2.0)
    masses = set()
    for s in range(3):
        env.reset(seed=s)
        masses.add(round(float(env.unwrapped.model.body_mass[env._obj] / env._mass0[env._obj]), 3))
    assert len(masses) == 3 and all(0.5 <= m <= 2.0 for m in masses)
    ok(f"object mass {m0:.3f} kg scaled by {sorted(masses)}; friction x2 applied")
    for cond, phys in TEST_CONDITIONS.items():
        e = make_env("FetchPush", phys)
        e.reset(seed=0)
        e.step(e.action_space.sample())
        e.close()
    ok(f"all {len(TEST_CONDITIONS)} test conditions run")

    print("4. Reward function matches the environment")
    env = make_env("FetchPush")
    obs, _ = env.reset(seed=0)
    obs, r, *_ = env.step(env.action_space.sample())
    mine = make_reward_fn(env)(obs["achieved_goal"][None], obs["desired_goal"][None])[0]
    assert mine == r, (mine, r)
    ok(f"reward {r}")

    print("5. Agent update + save/load")
    from agents.her_buffer import HERBuffer
    from agents.sac import SACAgent
    T, od, gd, ad = 50, obs["observation"].shape[0], obs["desired_goal"].shape[0], 4
    agent = SACAgent(od, gd, ad)
    buf = HERBuffer(od, gd, ad, T, 10_000, make_reward_fn(env))
    rng = np.random.default_rng(0)
    for _ in range(4):
        o, ag = rng.normal(size=(T + 1, od)), rng.normal(size=(T + 1, gd))
        g, a = rng.normal(size=(T, gd)), rng.uniform(-1, 1, (T, ad))
        buf.store_episode(o, ag, g, a)
        agent.update_normalizers(o, np.concatenate([g, ag]))
    stats = agent.update(buf.sample(64))
    a1 = agent.act(obs["observation"], obs["desired_goal"], deterministic=True)
    agent.save("/tmp/_check_agent.pt")
    a2 = SACAgent.load("/tmp/_check_agent.pt").act(obs["observation"], obs["desired_goal"],
                                                   deterministic=True)
    assert np.allclose(a1, a2, atol=1e-5)
    ok(f"losses {stats['critic_loss']:.3f} / {stats['actor_loss']:.3f}; reload gives same actions")

    print("6. Offscreen rendering (for videos)")
    try:
        env = make_env("FetchReach", render_mode="rgb_array")
        env.reset(seed=0)
        frame = env.render()
        ok(f"frame {frame.shape}")
    except Exception as e:  # videos are optional
        print(f"  WARN rendering failed ({e}); training still works")

    print("\nAll checks passed. Next: python -m scripts.train --config configs/reach.yaml --seed 0")


if __name__ == "__main__":
    main()

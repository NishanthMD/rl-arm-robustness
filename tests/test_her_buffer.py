import numpy as np

from agents.her_buffer import HERBuffer, Normalizer

THR = 0.05


def reward_fn(ag, g):
    return -(np.linalg.norm(ag - g, axis=-1) > THR).astype(np.float32)


def make_buffer(future_p=0.8, T=50, n_eps=20):
    buf = HERBuffer(obs_dim=3, goal_dim=3, act_dim=4, episode_len=T, capacity=10_000,
                    reward_fn=reward_fn, future_p=future_p, seed=0)
    rng = np.random.default_rng(1)
    for e in range(n_eps):
        # achieved goal moves along x; its x value encodes (episode, step)
        ag = np.zeros((T + 1, 3), np.float32)
        ag[:, 0] = e * 1000 + np.arange(T + 1)
        obs = ag.copy()
        g = np.full((T, 3), -999.0, np.float32)  # real goal: never reached
        act = rng.uniform(-1, 1, (T, 4)).astype(np.float32)
        buf.store_episode(obs, ag, g, act)
    return buf


def test_shapes():
    b = make_buffer().sample(256)
    assert b["obs"].shape == (256, 3) and b["obs2"].shape == (256, 3)
    assert b["act"].shape == (256, 4) and b["g"].shape == (256, 3)
    assert b["r"].shape == (256,)


def test_no_relabel_gives_real_goals_and_minus_one():
    b = make_buffer(future_p=0.0).sample(512)
    assert np.all(b["g"] == -999.0)
    assert np.all(b["r"] == -1.0)


def test_relabeled_goals_come_from_the_future_of_the_same_episode():
    b = make_buffer(future_p=1.0).sample(2000)
    ep_of_obs, t = np.divmod(b["obs"][:, 0], 1000)
    ep_of_goal, t_goal = np.divmod(b["g"][:, 0], 1000)
    assert np.all(ep_of_goal == ep_of_obs)
    assert np.all(t_goal >= t + 1) and np.all(t_goal <= 50)
    # obs2 is the next step
    assert np.all(b["obs2"][:, 0] == b["obs"][:, 0] + 1)
    # when the relabeled goal is the very next achieved goal, reward is 0
    hit = t_goal == t + 1
    assert hit.any() and np.all(b["r"][hit] == 0.0)
    assert np.all(b["r"][~hit] == -1.0)


def test_relabel_fraction():
    b = make_buffer(future_p=0.8).sample(20_000)
    frac = np.mean(b["g"][:, 0] != -999.0)
    assert 0.77 < frac < 0.83


def test_ring_buffer_wraps():
    buf = HERBuffer(3, 3, 4, 50, capacity=500, reward_fn=reward_fn)  # 10 episodes
    for _ in range(25):
        buf.store_episode(np.zeros((51, 3)), np.zeros((51, 3)), np.zeros((50, 3)), np.zeros((50, 4)))
    assert buf.n_eps == 10 and buf.ptr == 5


def test_normalizer():
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, (50_000, 4))
    n = Normalizer(4, clip=5.0)
    n.update(x[:25_000])
    n.update(x[25_000:])
    assert np.allclose(n.mean, 3.0, atol=0.05)
    assert np.allclose(n.std, 2.0, atol=0.05)
    z = n.normalize(x)
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1) < 0.02
    assert n.normalize(np.full(4, 1e6)).max() == 5.0

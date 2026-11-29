"""Replay buffer with Hindsight Experience Replay, and an input normalizer.

Pure numpy, so it can be tested without PyTorch or MuJoCo.
"""
import numpy as np


class Normalizer:
    """Running mean/std normalizer with clipping (as in the HER paper)."""

    def __init__(self, size, eps=1e-2, clip=5.0):
        self.size, self.eps, self.clip = size, eps, clip
        self.sum = np.zeros(size, np.float64)
        self.sumsq = np.zeros(size, np.float64)
        self.count = 0
        self.mean = np.zeros(size, np.float32)
        self.std = np.ones(size, np.float32)

    def update(self, x):
        x = np.asarray(x, np.float64).reshape(-1, self.size)
        self.sum += x.sum(0)
        self.sumsq += (x ** 2).sum(0)
        self.count += x.shape[0]
        mean = self.sum / self.count
        var = np.maximum(self.eps ** 2, self.sumsq / self.count - mean ** 2)
        self.mean = mean.astype(np.float32)
        self.std = np.sqrt(var).astype(np.float32)

    def normalize(self, x):
        return np.clip((x - self.mean) / self.std, -self.clip, self.clip).astype(np.float32)

    def state_dict(self):
        return {"sum": self.sum, "sumsq": self.sumsq, "count": self.count,
                "mean": self.mean, "std": self.std}

    def load_state_dict(self, d):
        self.sum, self.sumsq, self.count = d["sum"], d["sumsq"], d["count"]
        self.mean, self.std = d["mean"], d["std"]


class HERBuffer:
    """Stores whole episodes; relabels goals with the 'future' strategy at
    sampling time.

    future_p = 1 - 1/(1+k): with k=4 relabeled goals per real goal, 0.8 of
    sampled transitions get a goal the arm actually reached later in the
    same episode, so even failed episodes teach something.
    """

    def __init__(self, obs_dim, goal_dim, act_dim, episode_len, capacity,
                 reward_fn, future_p=0.8, seed=0):
        self.T = episode_len
        self.max_eps = max(1, capacity // episode_len)
        self.reward_fn = reward_fn
        self.future_p = future_p
        self.rng = np.random.default_rng(seed)
        T = episode_len
        self.obs = np.zeros((self.max_eps, T + 1, obs_dim), np.float32)
        self.ag = np.zeros((self.max_eps, T + 1, goal_dim), np.float32)
        self.g = np.zeros((self.max_eps, T, goal_dim), np.float32)
        self.act = np.zeros((self.max_eps, T, act_dim), np.float32)
        self.ptr = 0
        self.n_eps = 0

    @property
    def n_transitions(self):
        return self.n_eps * self.T

    def store_episode(self, obs, ag, g, act):
        """obs, ag: (T+1, dim); g, act: (T, dim)."""
        i = self.ptr
        self.obs[i], self.ag[i], self.g[i], self.act[i] = obs, ag, g, act
        self.ptr = (self.ptr + 1) % self.max_eps
        self.n_eps = min(self.n_eps + 1, self.max_eps)

    def sample(self, batch_size):
        T, rng = self.T, self.rng
        ep = rng.integers(0, self.n_eps, batch_size)
        t = rng.integers(0, T, batch_size)

        goals = self.g[ep, t].copy()
        her = rng.random(batch_size) < self.future_p
        # future step in [t+1, T]: a state reached after taking action t
        future_t = t + 1 + (rng.random(batch_size) * (T - t)).astype(np.int64)
        goals[her] = self.ag[ep[her], future_t[her]]

        ag_next = self.ag[ep, t + 1]
        return {
            "obs": self.obs[ep, t],
            "act": self.act[ep, t],
            "obs2": self.obs[ep, t + 1],
            "g": goals,
            "r": self.reward_fn(ag_next, goals),
        }

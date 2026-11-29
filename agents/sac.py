"""Goal-conditioned Soft Actor-Critic, written from scratch in PyTorch.

Pieces:
  - Actor: squashed Gaussian policy, a = tanh(u), u ~ N(mu, std)
  - Critic: two Q-networks; the target uses the smaller one (reduces
    overestimation)
  - Target critic updated by Polyak averaging
  - Entropy temperature alpha tuned automatically toward -act_dim
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.her_buffer import Normalizer

DEFAULT_AGENT_CFG = {
    "hidden": 256,
    "layers": 3,
    "lr": 1e-3,
    "gamma": 0.95,
    "tau": 0.05,
    "init_alpha": 1.0,
    "clip_obs": 5.0,
}


def mlp(in_dim, hidden, layers):
    mods, d = [], in_dim
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    return nn.Sequential(*mods)


class Actor(nn.Module):
    def __init__(self, in_dim, act_dim, hidden, layers):
        super().__init__()
        self.body = mlp(in_dim, hidden, layers)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, x, deterministic=False, with_logprob=True):
        h = self.body(x)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -20, 2)
        std = log_std.exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = None
        if with_logprob:
            # log N(u; mu, std), then the tanh change-of-variables correction,
            # written in a numerically stable form.
            logp = (-0.5 * ((u - mu) / std) ** 2 - log_std
                    - 0.5 * math.log(2 * math.pi)).sum(-1)
            logp = logp - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp


class Critic(nn.Module):
    def __init__(self, in_dim, act_dim, hidden, layers):
        super().__init__()
        self.q1 = nn.Sequential(mlp(in_dim + act_dim, hidden, layers), nn.Linear(hidden, 1))
        self.q2 = nn.Sequential(mlp(in_dim + act_dim, hidden, layers), nn.Linear(hidden, 1))

    def forward(self, x, a):
        xa = torch.cat([x, a], -1)
        return self.q1(xa).squeeze(-1), self.q2(xa).squeeze(-1)


class SACAgent:
    def __init__(self, obs_dim, goal_dim, act_dim, cfg=None, device="cpu"):
        self.cfg = {**DEFAULT_AGENT_CFG, **(cfg or {})}
        c = self.cfg
        self.dims = (obs_dim, goal_dim, act_dim)
        self.device = torch.device(device)
        self.gamma, self.tau = c["gamma"], c["tau"]

        self.o_norm = Normalizer(obs_dim, clip=c["clip_obs"])
        self.g_norm = Normalizer(goal_dim, clip=c["clip_obs"])

        in_dim = obs_dim + goal_dim
        self.actor = Actor(in_dim, act_dim, c["hidden"], c["layers"]).to(self.device)
        self.critic = Critic(in_dim, act_dim, c["hidden"], c["layers"]).to(self.device)
        self.critic_targ = copy.deepcopy(self.critic)
        for p in self.critic_targ.parameters():
            p.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c["lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=c["lr"])
        self.log_alpha = torch.tensor(math.log(c["init_alpha"]), device=self.device,
                                      requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=c["lr"])
        self.target_entropy = -float(act_dim)

    # ---------- inputs ----------
    def update_normalizers(self, obs, goals):
        """obs: (N, obs_dim); goals: (M, goal_dim), desired AND achieved,
        because HER feeds achieved goals in as goals."""
        self.o_norm.update(obs)
        self.g_norm.update(goals)

    def _input(self, obs, goals):
        x = np.concatenate([self.o_norm.normalize(obs), self.g_norm.normalize(goals)], -1)
        return torch.as_tensor(x, device=self.device)

    @property
    def alpha(self):
        return self.log_alpha.exp().detach()

    # ---------- acting ----------
    @torch.no_grad()
    def act(self, obs, goal, deterministic=False):
        x = self._input(obs[None], goal[None])
        a, _ = self.actor(x, deterministic=deterministic, with_logprob=False)
        return a[0].cpu().numpy()

    # ---------- learning ----------
    def update(self, batch):
        x = self._input(batch["obs"], batch["g"])
        x2 = self._input(batch["obs2"], batch["g"])
        a = torch.as_tensor(batch["act"], device=self.device)
        r = torch.as_tensor(batch["r"], device=self.device)
        alpha = self.alpha

        # Critic: y = r + gamma * (min Q_targ(s', a') - alpha * log pi(a'|s'))
        # Fetch episodes only end by time limit, so there is no done mask.
        with torch.no_grad():
            a2, logp2 = self.actor(x2)
            q1_t, q2_t = self.critic_targ(x2, a2)
            y = r + self.gamma * (torch.min(q1_t, q2_t) - alpha * logp2)
        q1, q2 = self.critic(x, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # Actor: maximise min Q(s, a~pi) - alpha * log pi
        for p in self.critic.parameters():
            p.requires_grad_(False)
        a_pi, logp = self.actor(x)
        q_pi = torch.min(*self.critic(x, a_pi))
        actor_loss = (alpha * logp - q_pi).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        for p in self.critic.parameters():
            p.requires_grad_(True)

        # Temperature: push policy entropy toward target_entropy
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # Polyak averaging of the target critic
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_targ.parameters()):
                pt.mul_(1 - self.tau).add_(self.tau * p)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.alpha.item(),
            "q_mean": q1.mean().item(),
            "entropy": -logp.mean().item(),
        }

    # ---------- saving ----------
    def save(self, path):
        torch.save({
            "dims": self.dims,
            "cfg": self.cfg,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_targ": self.critic_targ.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "o_norm": self.o_norm.state_dict(),
            "g_norm": self.g_norm.state_dict(),
        }, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        agent = cls(*ck["dims"], cfg=ck["cfg"], device=device)
        agent.actor.load_state_dict(ck["actor"])
        agent.critic.load_state_dict(ck["critic"])
        agent.critic_targ.load_state_dict(ck["critic_targ"])
        with torch.no_grad():
            agent.log_alpha.copy_(ck["log_alpha"].to(agent.device))
        agent.o_norm.load_state_dict(ck["o_norm"])
        agent.g_norm.load_state_dict(ck["g_norm"])
        return agent

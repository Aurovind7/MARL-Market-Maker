"""Actor-critic networks for continuous-action PPO.

A shared MLP design with a diagonal-Gaussian policy head (state-independent
log-std) and a separate value head. Actions are emitted *raw* (unbounded); the
environment clips them into valid ranges, so no tanh log-prob correction is
needed -- the squashing is part of the environment dynamics.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def mlp(sizes: Sequence[int], activation=nn.Tanh) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class GaussianActorCritic(nn.Module):
    """Diagonal-Gaussian actor with a separate critic."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: Sequence[int] = (64, 64),
        log_std_init: float = -0.5,
        init_bias: Sequence[float] | None = None,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.pi = mlp([obs_dim, *hidden, act_dim])
        self.vf = mlp([obs_dim, *hidden, 1])
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

        # Small final-layer weights for stable early training.
        last = self.pi[-1]
        assert isinstance(last, nn.Linear)
        nn.init.orthogonal_(last.weight, gain=0.01)
        nn.init.zeros_(last.bias)
        if init_bias is not None:
            with torch.no_grad():
                last.bias.copy_(torch.as_tensor(init_bias, dtype=torch.float32))

    # ----------------------------------------------------------- torch paths
    def distribution(self, obs: torch.Tensor) -> Normal:
        mu = self.pi(obs)
        std = torch.exp(self.log_std)
        return Normal(mu, std)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.vf(obs).squeeze(-1)

    def evaluate_actions(self, obs: torch.Tensor, act: torch.Tensor):
        dist = self.distribution(obs)
        logp = dist.log_prob(act).sum(axis=-1)
        entropy = dist.entropy().sum(axis=-1)
        value = self.value(obs)
        return logp, entropy, value

    # ----------------------------------------------------------- numpy paths
    @torch.no_grad()
    def step(self, obs_np: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Sample an action. Returns ``(action, log_prob, value)`` as numpy/floats."""
        obs = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        dist = self.distribution(obs)
        action = dist.sample()
        logp = dist.log_prob(action).sum(axis=-1)
        value = self.value(obs)
        return (
            action.squeeze(0).numpy(),
            float(logp.item()),
            float(value.item()),
        )

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Return an action only (mean if ``deterministic``)."""
        obs = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        if deterministic:
            return self.pi(obs).squeeze(0).numpy()
        dist = self.distribution(obs)
        return dist.sample().squeeze(0).numpy()

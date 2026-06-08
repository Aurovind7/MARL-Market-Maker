"""Minimal, self-contained PPO (clipped surrogate) for continuous actions.

Each :class:`PPOAgent` owns a :class:`GaussianActorCritic`, an optimizer, and a
:class:`RolloutBuffer`. The agent exposes:

* ``step(obs)`` -> ``(action, logp, value)`` for data collection,
* ``act(obs, deterministic)`` -> ``action`` for evaluation / frozen play,
* ``update()`` -> training statistics from the data in its buffer,
* ``save`` / ``load`` / ``clone_frozen`` for checkpointing and the opponent pool.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Sequence

import numpy as np
import torch

from agents.policies import GaussianActorCritic
from training.buffers import RolloutBuffer


class FrozenPolicy:
    """A non-learning snapshot of a policy, used as a fixed opponent."""

    def __init__(self, net: GaussianActorCritic):
        self.net = net
        self.net.eval()

    def act(self, obs_np: np.ndarray, deterministic: bool = False) -> np.ndarray:
        return self.net.act(obs_np, deterministic=deterministic)


class PPOAgent:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        ppo_cfg: Dict[str, Any],
        init_bias: Sequence[float] | None = None,
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.cfg = ppo_cfg
        self.net = GaussianActorCritic(
            obs_dim,
            act_dim,
            hidden=tuple(ppo_cfg["hidden"]),
            log_std_init=float(ppo_cfg["log_std_init"]),
            init_bias=init_bias,
        )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=float(ppo_cfg["lr"]))
        self.buffer = RolloutBuffer(gamma=float(ppo_cfg["gamma"]), lam=float(ppo_cfg["lam"]))

        self.clip = float(ppo_cfg["clip"])
        self.epochs = int(ppo_cfg["epochs"])
        self.minibatch_size = int(ppo_cfg["minibatch_size"])
        self.ent_coef = float(ppo_cfg["ent_coef"])
        self.vf_coef = float(ppo_cfg["vf_coef"])
        self.max_grad_norm = float(ppo_cfg["max_grad_norm"])

    # --------------------------------------------------------------- acting
    def step(self, obs_np: np.ndarray):
        return self.net.step(obs_np)

    def act(self, obs_np: np.ndarray, deterministic: bool = False) -> np.ndarray:
        return self.net.act(obs_np, deterministic=deterministic)

    # ------------------------------------------------------------- learning
    def update(self) -> Dict[str, float]:
        data = self.buffer.get()
        obs, act = data["obs"], data["act"]
        logp_old, ret, adv = data["logp"], data["ret"], data["adv"]
        n = obs.shape[0]
        idx = np.arange(n)

        stats = {"pi_loss": 0.0, "vf_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clipfrac": 0.0}
        n_updates = 0
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.minibatch_size):
                mb = idx[start:start + self.minibatch_size]
                mb_t = torch.as_tensor(mb, dtype=torch.long)
                logp, entropy, value = self.net.evaluate_actions(obs[mb_t], act[mb_t])

                ratio = torch.exp(logp - logp_old[mb_t])
                a = adv[mb_t]
                surr1 = ratio * a
                surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a
                pi_loss = -torch.min(surr1, surr2).mean()

                vf_loss = 0.5 * (value - ret[mb_t]).pow(2).mean()
                ent = entropy.mean()
                loss = pi_loss + self.vf_coef * vf_loss - self.ent_coef * ent

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = (logp_old[mb_t] - logp).mean().clamp_min(0).item()
                    clipfrac = ((ratio - 1.0).abs() > self.clip).float().mean().item()
                stats["pi_loss"] += float(pi_loss.item())
                stats["vf_loss"] += float(vf_loss.item())
                stats["entropy"] += float(ent.item())
                stats["approx_kl"] += approx_kl
                stats["clipfrac"] += clipfrac
                n_updates += 1

        for k in stats:
            stats[k] /= max(n_updates, 1)
        self.buffer.clear()
        return stats

    # --------------------------------------------------------- (de)serialize
    def state_dict(self) -> Dict[str, Any]:
        return {
            "net": self.net.state_dict(),
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden": list(self.cfg["hidden"]),
            "log_std_init": float(self.cfg["log_std_init"]),
        }

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path: str, map_location: str = "cpu") -> None:
        sd = torch.load(path, map_location=map_location, weights_only=False)
        self.net.load_state_dict(sd["net"])

    def clone_frozen(self) -> FrozenPolicy:
        """Deep-copy the current network into a non-learning opponent."""
        net_copy = copy.deepcopy(self.net)
        return FrozenPolicy(net_copy)


def load_agent(path: str, ppo_cfg: Dict[str, Any], map_location: str = "cpu") -> PPOAgent:
    """Construct a :class:`PPOAgent` matching a saved checkpoint and load it."""
    sd = torch.load(path, map_location=map_location, weights_only=False)
    cfg = dict(ppo_cfg)
    cfg["hidden"] = sd.get("hidden", ppo_cfg["hidden"])
    cfg["log_std_init"] = sd.get("log_std_init", ppo_cfg["log_std_init"])
    agent = PPOAgent(sd["obs_dim"], sd["act_dim"], cfg)
    agent.net.load_state_dict(sd["net"])
    return agent

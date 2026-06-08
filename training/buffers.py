"""Rollout buffer with GAE-Lambda advantage estimation.

Transitions are added one *complete path* (episode segment) at a time via
:meth:`RolloutBuffer.add_path`, which computes GAE for that path immediately.
Collecting whole episodes means paths always terminate, so the bootstrap value
is zero and we avoid interleaving issues when several agents (e.g. multiple
informed traders sharing one policy) write to the same buffer.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, gamma: float = 0.99, lam: float = 0.95):
        self.gamma = gamma
        self.lam = lam
        self._reset()

    def _reset(self) -> None:
        self.obs: list[np.ndarray] = []
        self.act: list[np.ndarray] = []
        self.logp: list[float] = []
        self.val: list[float] = []
        self.adv: list[float] = []
        self.ret: list[float] = []

    def clear(self) -> None:
        self._reset()

    def __len__(self) -> int:
        return len(self.obs)

    def add_path(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        logp: np.ndarray,
        val: np.ndarray,
        rew: np.ndarray,
        last_val: float = 0.0,
    ) -> None:
        """Add one path and compute its GAE advantages / returns.

        Shapes: ``obs (T, obs_dim)``, ``act (T, act_dim)``, ``logp (T,)``,
        ``val (T,)``, ``rew (T,)``.
        """
        obs = np.asarray(obs, dtype=np.float32)
        act = np.asarray(act, dtype=np.float32)
        logp = np.asarray(logp, dtype=np.float32)
        val = np.asarray(val, dtype=np.float32)
        rew = np.asarray(rew, dtype=np.float32)
        T = len(rew)
        if T == 0:
            return

        vals = np.append(val, np.float32(last_val))
        adv = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in range(T - 1, -1, -1):
            delta = rew[t] + self.gamma * vals[t + 1] - vals[t]
            gae = delta + self.gamma * self.lam * gae
            adv[t] = gae
        ret = adv + val

        for t in range(T):
            self.obs.append(obs[t])
            self.act.append(act[t])
            self.logp.append(float(logp[t]))
            self.val.append(float(val[t]))
            self.adv.append(float(adv[t]))
            self.ret.append(float(ret[t]))

    def get(self) -> Dict[str, torch.Tensor]:
        """Return all stored data as tensors, with advantages normalized."""
        obs = torch.as_tensor(np.array(self.obs), dtype=torch.float32)
        act = torch.as_tensor(np.array(self.act), dtype=torch.float32)
        logp = torch.as_tensor(np.array(self.logp), dtype=torch.float32)
        ret = torch.as_tensor(np.array(self.ret), dtype=torch.float32)
        adv = torch.as_tensor(np.array(self.adv), dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return {"obs": obs, "act": act, "logp": logp, "ret": ret, "adv": adv}

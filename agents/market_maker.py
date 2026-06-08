"""Market-maker agents: a PPO learner factory and an Avellaneda-Stoikov baseline.

Both consume the *same* normalized observation vector the environment produces
and emit the *same* raw action ``[half_spread, reservation_offset]`` that the
environment clips, so they are drop-in interchangeable in training and eval.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from env.l1_market_env import MM_ACT_DIM, MM_OBS_DIM
from training.ppo import PPOAgent


def make_mm_agent(cfg: Dict[str, Any]) -> PPOAgent:
    """Create a PPO market maker with an action-bias warm start on the spread."""
    init_half_spread = float(cfg["ppo"].get("init_half_spread", 0.6))
    init_bias = [init_half_spread, 0.0]  # start with a sensible spread, no skew
    return PPOAgent(MM_OBS_DIM, MM_ACT_DIM, cfg["ppo"], init_bias=init_bias)


class BaselineMM:
    """Naive fixed-spread market maker (the comparison baseline).

    Quotes a constant symmetric half-spread with no inventory skew and no
    volatility adaptation -- the textbook un-optimized market maker. The
    self-play MM is expected to beat it by (a) skewing quotes to control
    inventory and (b) widening with volatility. Set ``inv_skew_coef`` /
    ``spread_vol_coef`` > 0 to recover an Avellaneda-Stoikov-style rule.
    """

    def __init__(self, cfg: Dict[str, Any], base_spread: float | None = None,
                 spread_vol_coef: float = 0.0, inv_skew_coef: float = 0.0):
        e = cfg["env"]
        self.max_inventory = float(e["max_inventory"])
        self.vol_scale = float(e["vol_scale"])
        self.delta_min = float(e["delta_min"])
        self.delta_max = float(e["delta_max"])
        self.skew_max = float(e["skew_max"])
        # default constant half-spread ~ the mid of the viable range
        self.base_spread = float(base_spread) if base_spread is not None \
            else float(e.get("baseline_half_spread", 1.6))
        self.spread_vol_coef = spread_vol_coef
        self.inv_skew_coef = inv_skew_coef

    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        q = float(obs[1]) * self.max_inventory      # de-normalize inventory
        vol = float(obs[2]) * self.vol_scale        # de-normalize vol estimate
        half_spread = np.clip(
            self.base_spread + self.spread_vol_coef * vol, self.delta_min, self.delta_max
        )
        offset = np.clip(-self.inv_skew_coef * q, -self.skew_max, self.skew_max)
        return np.array([half_spread, offset], dtype=np.float32)

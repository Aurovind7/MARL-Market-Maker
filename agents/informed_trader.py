"""Informed-trader agents: a PPO learner factory and a greedy baseline.

The informed trader receives a noisy private signal of the mispricing
``d = v - m`` and trades to exploit it: buy when the asset looks underpriced
(``d > 0``), sell when overpriced. Multiple informed traders share one PPO
policy (parameter sharing) but receive independent signals.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from env.l1_market_env import TRADER_ACT_DIM, TRADER_OBS_DIM
from training.ppo import PPOAgent


def make_trader_agent(cfg: Dict[str, Any]) -> PPOAgent:
    """Create a PPO informed-trader policy (shared across all informed agents)."""
    return PPOAgent(TRADER_OBS_DIM, TRADER_ACT_DIM, cfg["ppo"], init_bias=[0.0])


class BaselineTrader:
    """Greedy, quote-aware informed trader.

    It only picks off the MM when the (signed) mispricing beats the relevant
    half-quote, i.e. when the expected value clears the price it would pay/get:
    buy when ``signal > offset + half_spread`` (the ask premium over mid), sell
    when ``-signal > half_spread - offset`` (the bid discount). Size scales with
    the edge -- exactly the Glosten-Milgrom logic the spread is meant to deter.
    """

    def __init__(self, cfg: Dict[str, Any], gain: float = 1.0):
        e = cfg["env"]
        self.signal_scale = float(e["signal_scale"])
        self.max_trade_size = float(e["max_trade_size"])
        self.delta_max = float(e["delta_max"])
        self.skew_max = float(e["skew_max"])
        self.gain = gain

    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        signal = float(obs[0]) * self.signal_scale          # mispricing estimate (v - m)
        half_spread = float(obs[6]) * self.delta_max         # prevailing quote
        offset = float(obs[7]) * self.skew_max
        ask_premium = offset + half_spread                   # ask - mid
        bid_discount = half_spread - offset                  # mid - bid

        buy_edge = signal - ask_premium                      # profit buying at ask
        sell_edge = -signal - bid_discount                   # profit selling at bid
        if buy_edge > 0:
            qty = self.gain * buy_edge
        elif sell_edge > 0:
            qty = -self.gain * sell_edge
        else:
            qty = 0.0
        qty = float(np.clip(qty, -self.max_trade_size, self.max_trade_size))
        return np.array([qty], dtype=np.float32)

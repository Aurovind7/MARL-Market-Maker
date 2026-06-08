"""Multi-agent level-1 market-making environment.

A lightweight limit-order-book-inspired simulator combining three classic
microstructure ideas:

* **Glosten-Milgrom**: informed traders hold a private signal of value and
  their flow imposes adverse selection on the market maker.
* **Kyle (1985)**: order flow has linear price impact; informed agents trade to
  exploit the gap between the latent fundamental and the lagging mid.
* **Avellaneda-Stoikov**: the MM controls a reservation-price skew and a
  half-spread to balance spread capture against inventory risk.

The environment is *multi-agent*: ``reset`` / ``step`` use dict APIs keyed by
``"mm"`` and ``"trader_0" .. "trader_{n-1}"``. It is fully deterministic given a
seed. Single-agent training wrappers live in the training scripts.

Agent action conventions (raw, unbounded -- the env clips into valid ranges):

* MM action ``[a0, a1]``: ``half_spread = clip(a0, delta_min, delta_max)``,
  ``reservation_offset = clip(a1, -skew_max, skew_max)``.
* Trader action ``[a0]``: ``trade_qty = clip(a0, -max_trade_size, +max_trade_size)``
  (>0 buys at ask, <0 sells at bid).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

try:  # gymnasium is used only for the Box spaces; the env is multi-agent.
    from gymnasium import spaces
    _HAS_GYM = True
except Exception:  # pragma: no cover
    _HAS_GYM = False

from .dynamics import Estimators, FundamentalProcess, MidPriceModel, informed_signal
from .orderbook_sim import NoiseTrader, compute_quotes, execute

MM_OBS_DIM = 5
MM_ACT_DIM = 2
TRADER_OBS_DIM = 8
TRADER_ACT_DIM = 1


class L1MarketEnv:
    """Self-play market-making environment with informed adversaries."""

    def __init__(self, cfg: Dict[str, Any]):
        e = cfg["env"]
        self.cfg = cfg
        self.e = e

        self.init_price = float(e["init_price"])
        self.n_informed = int(e["n_informed"])
        self.max_steps = int(e["max_steps"])

        self.delta_min = float(e["delta_min"])
        self.delta_max = float(e["delta_max"])
        self.skew_max = float(e["skew_max"])
        self.max_trade_size = float(e["max_trade_size"])

        self.inventory_penalty = float(e["inventory_penalty"])
        self.trader_inventory_penalty = float(e["trader_inventory_penalty"])
        self.signal_strength = float(e["signal_strength"])
        self.signal_base_noise = float(e["signal_base_noise"])

        # normalization scales
        self.max_inventory = float(e["max_inventory"])
        self.max_trader_inventory = float(e["max_trader_inventory"])
        self.price_scale = float(e["price_scale"])
        self.vol_scale = float(e["vol_scale"])
        self.ofi_scale = float(e["ofi_scale"])
        self.signal_scale = float(e["signal_scale"])
        self.reward_scale_mm = float(e["reward_scale_mm"])
        self.reward_scale_trader = float(e["reward_scale_trader"])

        # volatility randomization (domain randomization so the MM learns to
        # condition its spread on the observed volatility estimate)
        self.base_sigma = float(e["sigma"])
        self.randomize_sigma = bool(e.get("randomize_sigma", False))
        self.sigma_min = float(e.get("sigma_min", 0.2))
        self.sigma_max = float(e.get("sigma_max", 1.2))
        # Reweight each episode's *learning signal* by base_sigma/sigma so that
        # high-volatility episodes (which have proportionally larger PnL swings)
        # do not dominate the PPO gradient and bias the MM toward over-widening.
        self.normalize_reward_by_vol = bool(e.get("normalize_reward_by_vol", True))
        self._vol_norm = 1.0

        # dynamics modules
        self.fundamental = FundamentalProcess(
            self.init_price, self.base_sigma, float(e["phi"]), float(e.get("momentum_rho", 0.0))
        )
        self.mid_model = MidPriceModel(float(e["kappa"]), float(e["impact"]))
        self.noise = NoiseTrader(float(e["noise_intensity"]), float(e["liquidity_scale"]))
        self.est = Estimators(float(e["vol_beta"]), float(e["ofi_beta"]))

        # spaces (Box; observations are normalized roughly to O(1))
        if _HAS_GYM:
            self.mm_observation_space = spaces.Box(-np.inf, np.inf, (MM_OBS_DIM,), np.float32)
            self.mm_action_space = spaces.Box(-np.inf, np.inf, (MM_ACT_DIM,), np.float32)
            self.trader_observation_space = spaces.Box(-np.inf, np.inf, (TRADER_OBS_DIM,), np.float32)
            self.trader_action_space = spaces.Box(-np.inf, np.inf, (TRADER_ACT_DIM,), np.float32)

        self.mm_obs_dim = MM_OBS_DIM
        self.mm_act_dim = MM_ACT_DIM
        self.trader_obs_dim = TRADER_OBS_DIM
        self.trader_act_dim = TRADER_ACT_DIM

        self.rng = np.random.default_rng(int(cfg.get("seed", 0)))
        self._init_state()

    # ------------------------------------------------------------------ utils
    def set_signal_strength(self, strength: float) -> None:
        """Set the informed signal quality (used by the self-play curriculum)."""
        self.signal_strength = float(np.clip(strength, 0.0, 1.0))

    def trader_keys(self) -> List[str]:
        return [f"trader_{i}" for i in range(self.n_informed)]

    def mm_mark_to_market(self) -> float:
        """Current MM mark-to-market PnL (cash + inventory * mid)."""
        return float(self.cash_mm + self.q_mm * self.m)

    def total_trader_mark_to_market(self) -> float:
        """Aggregate informed-trader mark-to-market PnL."""
        return float(np.sum(self.cash_tr + self.q_tr * self.m))

    def _init_state(self) -> None:
        self.t = 0
        self.v = self.init_price          # latent fundamental
        self.m = self.init_price          # observable mid
        self.q_mm = 0.0                   # MM inventory
        self.cash_mm = 0.0
        self.q_tr = np.zeros(self.n_informed)   # trader inventories
        self.cash_tr = np.zeros(self.n_informed)
        self.fundamental.reset()
        self.est.reset(self.fundamental.sigma)
        self.prev_pnl_mm = 0.0
        self.prev_pnl_tr = np.zeros(self.n_informed)
        self.last_half_spread = self.delta_min
        self.last_offset = 0.0

    # --------------------------------------------------------------- core API
    def reset(self, seed: int | None = None) -> Dict[str, np.ndarray]:
        """Reset the episode. Passing ``seed`` makes the episode reproducible."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.randomize_sigma:
            self.fundamental.sigma = float(self.rng.uniform(self.sigma_min, self.sigma_max))
        else:
            self.fundamental.sigma = self.base_sigma
        self._vol_norm = (
            self.base_sigma / self.fundamental.sigma if self.normalize_reward_by_vol else 1.0
        )
        self._init_state()
        return self._observations(signals=[0.0] * self.n_informed)

    def step(self, actions: Dict[str, np.ndarray]):
        """Advance one step given a dict of agent actions.

        Returns ``(obs, rewards, terminated, info)`` with dict-valued obs and
        rewards keyed by agent id.
        """
        # 1) decode MM action -> quotes around the current mid
        mm_a = np.asarray(actions["mm"], dtype=np.float64).reshape(-1)
        half_spread = float(np.clip(mm_a[0], self.delta_min, self.delta_max))
        offset = float(np.clip(mm_a[1], -self.skew_max, self.skew_max))
        bid, ask = compute_quotes(self.m, offset, half_spread)
        self.last_half_spread = half_spread
        self.last_offset = offset

        # 2) decode informed trader actions
        informed_orders: List[float] = []
        for key in self.trader_keys():
            a = float(np.asarray(actions[key], dtype=np.float64).reshape(-1)[0])
            qty = float(np.clip(a, -self.max_trade_size, self.max_trade_size))
            informed_orders.append(qty)

        # 3) uninformed flow (price-sensitive) + matching
        ask_dist = ask - self.m   # = offset + half_spread
        bid_dist = self.m - bid   # = half_spread - offset
        noise_buy, noise_sell = self.noise.generate(self.rng, ask_dist, bid_dist)
        fills = execute(bid, ask, informed_orders, noise_buy, noise_sell)

        # 4) apply fills
        self.cash_mm += fills.mm_cash_delta
        self.q_mm += fills.mm_inventory_delta
        for i in range(self.n_informed):
            self.cash_tr[i] += fills.trader_cash_delta.get(i, 0.0)
            self.q_tr[i] += fills.trader_inventory_delta.get(i, 0.0)

        # 5) evolve fundamental, then update the mid (price discovery + impact)
        m_prev = self.m
        self.v = self.fundamental.step(self.v, self.rng)
        self.m = self.mid_model.update(self.m, self.v, fills.net_flow)
        dm = self.m - m_prev
        self.est.update(dm, fills.net_flow)

        # 6) rewards = change in mark-to-market PnL (- risk penalties)
        pnl_mm = self.cash_mm + self.q_mm * self.m
        r_mm = (pnl_mm - self.prev_pnl_mm)
        r_mm -= self.inventory_penalty * (self.q_mm ** 2)
        r_mm *= self.reward_scale_mm * self._vol_norm
        self.prev_pnl_mm = pnl_mm

        rewards: Dict[str, float] = {"mm": float(r_mm)}
        signals: List[float] = []
        for i, key in enumerate(self.trader_keys()):
            pnl_i = self.cash_tr[i] + self.q_tr[i] * self.m
            r_i = (pnl_i - self.prev_pnl_tr[i])
            r_i -= self.trader_inventory_penalty * (self.q_tr[i] ** 2)
            r_i *= self.reward_scale_trader * self._vol_norm
            self.prev_pnl_tr[i] = pnl_i
            rewards[key] = float(r_i)

        # 7) draw next-step private signals of the exploitable mispricing. With
        # momentum this is the *forward* fundamental (where price is heading)
        # minus the lagging mid -- the informed trader's genuine edge.
        mispricing = self.fundamental.forward_value(self.v) - self.m
        for _ in range(self.n_informed):
            signals.append(
                informed_signal(mispricing, self.signal_strength, self.signal_base_noise, self.rng)
            )

        self.t += 1
        terminated = self.t >= self.max_steps
        obs = self._observations(signals=signals)

        info = {
            "half_spread": half_spread,
            "spread": 2.0 * half_spread,
            "offset": offset,
            "bid": bid,
            "ask": ask,
            "mid": self.m,
            "fundamental": self.v,
            "mispricing": mispricing,
            "q_mm": self.q_mm,
            "vol_est": self.est.vol_est,
            "ofi_est": self.est.ofi_est,
            "net_flow": fills.net_flow,
            "informed_buys": sum(o for o in informed_orders if o > 0),
            "informed_sells": -sum(o for o in informed_orders if o < 0),
            "pnl_mm": pnl_mm,
            "signal_strength": self.signal_strength,
        }
        return obs, rewards, terminated, info

    # ------------------------------------------------------------ observations
    def _mm_obs(self) -> np.ndarray:
        return np.array(
            [
                (self.m - self.init_price) / self.price_scale,
                self.q_mm / self.max_inventory,
                self.est.vol_est / self.vol_scale,
                self.est.ofi_est / self.ofi_scale,
                self.t / self.max_steps,
            ],
            dtype=np.float32,
        )

    def _trader_obs(self, idx: int, signal: float) -> np.ndarray:
        # Includes the prevailing MM quote (last half-spread / skew) so the
        # informed trader can decide whether the mispricing beats the spread.
        return np.array(
            [
                signal / self.signal_scale,
                self.q_tr[idx] / self.max_trader_inventory,
                self.est.vol_est / self.vol_scale,
                (self.m - self.init_price) / self.price_scale,
                self.est.ofi_est / self.ofi_scale,
                self.t / self.max_steps,
                self.last_half_spread / self.delta_max,
                self.last_offset / self.skew_max,
            ],
            dtype=np.float32,
        )

    def _observations(self, signals: List[float]) -> Dict[str, np.ndarray]:
        obs: Dict[str, np.ndarray] = {"mm": self._mm_obs()}
        for i, key in enumerate(self.trader_keys()):
            obs[key] = self._trader_obs(i, signals[i])
        return obs

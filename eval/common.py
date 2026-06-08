"""Shared evaluation helpers: env construction, checkpoint loading, episode runs.

``run_episode`` plays one deterministic (by default) episode and records the
per-step quantities needed for the experiments: spreads, inventory, skew, the
volatility estimate, mispricing, order flow, and an adverse-selection proxy.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from env.l1_market_env import L1MarketEnv
from training.ppo import PPOAgent, load_agent
from utils.config import deep_copy


def build_env(cfg: Dict[str, Any], env_overrides: Dict[str, Any] | None = None) -> L1MarketEnv:
    """Build an env, optionally overriding ``cfg['env']`` keys (e.g. sigma)."""
    c = deep_copy(cfg)
    if env_overrides:
        c["env"].update(env_overrides)
    return L1MarketEnv(c)


def load_mm_agent(cfg: Dict[str, Any], path: str) -> PPOAgent:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"MM checkpoint not found: {path}\n"
            f"Train one first:  python -m training.self_play --config configs/base.yaml"
        )
    return load_agent(path, cfg["ppo"])


def load_trader_agent(cfg: Dict[str, Any], path: str) -> PPOAgent | None:
    if not os.path.exists(path):
        return None
    return load_agent(path, cfg["ppo"])


@dataclass
class EpisodeRecord:
    spreads: List[float] = field(default_factory=list)
    half_spreads: List[float] = field(default_factory=list)
    offsets: List[float] = field(default_factory=list)
    inventories: List[float] = field(default_factory=list)
    vols: List[float] = field(default_factory=list)
    mispricings: List[float] = field(default_factory=list)
    mids: List[float] = field(default_factory=list)
    fundamentals: List[float] = field(default_factory=list)
    net_flows: List[float] = field(default_factory=list)
    informed_volume: List[float] = field(default_factory=list)
    mm_rewards: List[float] = field(default_factory=list)
    trader_rewards: List[float] = field(default_factory=list)
    mm_pnl: float = 0.0
    trader_pnl: float = 0.0
    adverse_selection: float = 0.0

    def as_arrays(self) -> Dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.__dict__.items()
                if isinstance(v, list)}


def run_episode(env: L1MarketEnv, mm_policy, trader_policy, signal_strength: float,
                seed: int, deterministic: bool = True) -> EpisodeRecord:
    env.set_signal_strength(signal_strength)
    obs = env.reset(seed=seed)
    keys = env.trader_keys()
    rec = EpisodeRecord()

    done = False
    while not done:
        a_mm = mm_policy.act(obs["mm"], deterministic=deterministic)
        actions: Dict[str, np.ndarray] = {"mm": a_mm}
        for key in keys:
            actions[key] = trader_policy.act(obs[key], deterministic=deterministic)

        obs, rew, done, info = env.step(actions)

        rec.spreads.append(info["spread"])
        rec.half_spreads.append(info["half_spread"])
        rec.offsets.append(info["offset"])
        rec.inventories.append(info["q_mm"])
        rec.vols.append(info["vol_est"])
        rec.mispricings.append(info["mispricing"])
        rec.mids.append(info["mid"])
        rec.fundamentals.append(info["fundamental"])
        rec.net_flows.append(info["net_flow"])
        rec.informed_volume.append(info["informed_buys"] + info["informed_sells"])
        rec.mm_rewards.append(rew["mm"])
        rec.trader_rewards.append(sum(rew[k] for k in keys))
        # Adverse-selection markout: MM's PnL *on informed fills only*, marked to
        # the post-trade mid. MM sold the informed buys at the ask and bought the
        # informed sells at the bid; if the mid then moved against it, that loss
        # is the informational adverse selection (grows as the signal sharpens).
        rec.adverse_selection += (
            info["informed_buys"] * (info["mid"] - info["ask"])
            + info["informed_sells"] * (info["bid"] - info["mid"])
        )

    rec.mm_pnl = env.mm_mark_to_market()
    rec.trader_pnl = env.total_trader_mark_to_market()
    return rec


def run_many(env: L1MarketEnv, mm_policy, trader_policy, signal_strength: float,
             n_episodes: int, base_seed: int, deterministic: bool = True) -> List[EpisodeRecord]:
    return [
        run_episode(env, mm_policy, trader_policy, signal_strength, base_seed + i, deterministic)
        for i in range(n_episodes)
    ]

"""Rollout collection for the multi-agent environment.

Runs complete episodes, querying the MM and informed-trader policies each step.
Learning sides (those given a buffer) sample via ``policy.step`` and have their
transitions stored as GAE paths; fixed sides (baselines / frozen pool opponents)
act via ``policy.act``. Returns aggregate episode metrics for logging.

Informed traders share a single policy; each contributes an independent path to
the trader buffer (parameter sharing => more data per rollout).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class RolloutStats:
    mm_return: float = 0.0
    trader_return: float = 0.0
    mm_pnl: float = 0.0
    trader_pnl: float = 0.0
    mean_spread: float = 0.0
    mean_abs_inventory: float = 0.0
    mean_abs_offset: float = 0.0
    n_episodes: int = 0
    extras: Dict[str, float] = field(default_factory=dict)


def collect_episodes(
    env,
    mm_policy,
    trader_policy,
    n_episodes: int,
    signal_strength: float,
    base_seed: int,
    learn_mm: bool,
    learn_trader: bool,
    mm_buffer=None,
    trader_buffer=None,
    opp_deterministic: bool = False,
) -> RolloutStats:
    env.set_signal_strength(signal_strength)
    keys = env.trader_keys()
    n_tr = len(keys)

    agg = RolloutStats()
    tot_spread = tot_absinv = tot_absoff = 0.0
    tot_steps = 0

    for ep in range(n_episodes):
        obs = env.reset(seed=base_seed + ep)

        mm_o: List[np.ndarray] = []
        mm_a: List[np.ndarray] = []
        mm_lp: List[float] = []
        mm_v: List[float] = []
        mm_r: List[float] = []

        tr_o: List[List[np.ndarray]] = [[] for _ in range(n_tr)]
        tr_a: List[List[np.ndarray]] = [[] for _ in range(n_tr)]
        tr_lp: List[List[float]] = [[] for _ in range(n_tr)]
        tr_v: List[List[float]] = [[] for _ in range(n_tr)]
        tr_r: List[List[float]] = [[] for _ in range(n_tr)]

        done = False
        ep_mm_ret = 0.0
        ep_tr_ret = 0.0
        while not done:
            # --- MM action ---
            if learn_mm:
                a_mm, lp_mm, v_mm = mm_policy.step(obs["mm"])
            else:
                a_mm = mm_policy.act(obs["mm"], deterministic=opp_deterministic)
            actions: Dict[str, np.ndarray] = {"mm": a_mm}

            # --- trader actions (shared policy) ---
            step_tr = []
            for i, key in enumerate(keys):
                if learn_trader:
                    a_i, lp_i, v_i = trader_policy.step(obs[key])
                    step_tr.append((a_i, lp_i, v_i))
                else:
                    a_i = trader_policy.act(obs[key], deterministic=opp_deterministic)
                    step_tr.append((a_i, None, None))
                actions[key] = step_tr[i][0]

            prev_obs = obs
            obs, rew, done, info = env.step(actions)

            if learn_mm:
                mm_o.append(prev_obs["mm"]); mm_a.append(a_mm)
                mm_lp.append(lp_mm); mm_v.append(v_mm); mm_r.append(rew["mm"])
            if learn_trader:
                for i, key in enumerate(keys):
                    a_i, lp_i, v_i = step_tr[i]
                    tr_o[i].append(prev_obs[key]); tr_a[i].append(a_i)
                    tr_lp[i].append(lp_i); tr_v[i].append(v_i); tr_r[i].append(rew[key])

            ep_mm_ret += rew["mm"]
            ep_tr_ret += sum(rew[k] for k in keys)
            tot_spread += info["spread"]
            tot_absinv += abs(info["q_mm"])
            tot_absoff += abs(info["offset"])
            tot_steps += 1

        # flush paths (episodes terminate, so bootstrap value = 0)
        if learn_mm and mm_buffer is not None and len(mm_r) > 0:
            mm_buffer.add_path(
                np.array(mm_o), np.array(mm_a), np.array(mm_lp),
                np.array(mm_v), np.array(mm_r), last_val=0.0,
            )
        if learn_trader and trader_buffer is not None:
            for i in range(n_tr):
                if len(tr_r[i]) > 0:
                    trader_buffer.add_path(
                        np.array(tr_o[i]), np.array(tr_a[i]), np.array(tr_lp[i]),
                        np.array(tr_v[i]), np.array(tr_r[i]), last_val=0.0,
                    )

        agg.mm_return += ep_mm_ret
        agg.trader_return += ep_tr_ret
        agg.mm_pnl += env.mm_mark_to_market()
        agg.trader_pnl += env.total_trader_mark_to_market()
        agg.n_episodes += 1

    n = max(agg.n_episodes, 1)
    agg.mm_return /= n
    agg.trader_return /= n
    agg.mm_pnl /= n
    agg.trader_pnl /= n
    steps = max(tot_steps, 1)
    agg.mean_spread = tot_spread / steps
    agg.mean_abs_inventory = tot_absinv / steps
    agg.mean_abs_offset = tot_absoff / steps
    return agg

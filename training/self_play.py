"""Self-play MARL training loop for market making.

A market maker and informed trader(s) learn simultaneously. To approximate a
Nash-like (non-exploitable) MM we add the standard self-play stabilizers:

* **Opponent pool** -- snapshots of past MM and trader policies (seeded with the
  heuristic baselines). Each iteration may pit a learner against a *frozen*
  opponent sampled from the pool, preventing co-adaptation cycles and over-
  fitting to the current opponent.
* **Curriculum** -- the informed signal strength ramps from weak to perfect, so
  the MM first learns to capture spread, then to survive adverse selection.
* **Periodic evaluation** against a fixed strong adversary, checkpointing the
  best (least exploitable / most profitable) MM.

Run:
    python -m training.self_play --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.informed_trader import BaselineTrader, make_trader_agent
from agents.market_maker import BaselineMM, make_mm_agent
from env.l1_market_env import L1MarketEnv
from training.rollout import collect_episodes
from utils.config import add_common_args, config_from_args
from utils.metrics import Logger, ensure_dir, save_line_plot
from utils.seeding import seed_everything


class PolicyPool:
    """Bounded pool of frozen opponent policies (anything with ``.act``)."""

    def __init__(self, maxlen: int):
        self.maxlen = maxlen
        self.items: list = []

    def add(self, policy) -> None:
        self.items.append(policy)
        if len(self.items) > self.maxlen:
            # keep the most recent snapshots plus the very first (the baseline)
            self.items = [self.items[0]] + self.items[-(self.maxlen - 1):]

    def sample(self, rng: np.random.Generator):
        return self.items[int(rng.integers(len(self.items)))]

    def __len__(self) -> int:
        return len(self.items)


def signal_curriculum(it: int, iters: int, start: float, end: float, frac: float) -> float:
    ramp = max(1, int(frac * iters))
    f = min(1.0, it / ramp)
    return float(start + (end - start) * f)


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Self-play MARL market making"))
    args = parser.parse_args()
    cfg = config_from_args(args)

    seed_everything(int(cfg["seed"]))
    rng = np.random.default_rng(int(cfg["seed"]) + 777)

    env = L1MarketEnv(cfg)
    mm = make_mm_agent(cfg)
    trader = make_trader_agent(cfg)
    logger = Logger(cfg, run_name="self_play")

    sp = cfg["self_play"]
    iters = int(sp["iterations"])
    n_eps = int(sp["rollout_episodes"])
    p_frozen = float(sp["p_frozen"])
    eval_strength = float(cfg["eval"]["signal_strength"])
    ckpt_dir = ensure_dir(sp["checkpoint_dir"])

    # Pools seeded with the heuristic baselines so frozen play is meaningful early.
    mm_pool = PolicyPool(int(sp["pool_size"]))
    trader_pool = PolicyPool(int(sp["pool_size"]))
    mm_pool.add(BaselineMM(cfg))
    trader_pool.add(BaselineTrader(cfg))

    greedy_trader = BaselineTrader(cfg)  # strong stationary adversary (effective Nash adversary)
    eval_trader = BaselineTrader(cfg)    # fixed strong adversary for benchmarking
    anchor_greedy_prob = float(sp.get("anchor_greedy_prob", 0.5))

    hist = {"it": [], "mm_pnl": [], "trader_pnl": [], "spread": [], "abs_inv": [], "strength": []}
    best_mm_pnl = -1e18

    logger.info(
        f"[self_play] iterations={iters} episodes/iter={n_eps} n_informed={env.n_informed} "
        f"(two-phase: MM anchored vs strong adversary, trader co-evolves)"
    )
    for it in range(iters):
        strength = signal_curriculum(
            it, iters, float(sp["curriculum_start"]), float(sp["curriculum_end"]),
            float(sp["curriculum_frac"]),
        )
        seed = 10_000 + it * n_eps

        # --- Phase A: the MM learns against a *strong* adversary ---------------
        # The learned informed trader is weaker than the greedy quote-aware rule,
        # so we anchor the MM against the greedy adversary (and the frozen pool)
        # to ensure it faces real adverse selection and becomes non-exploitable.
        r = rng.random()
        if r < anchor_greedy_prob:
            opp, mode = greedy_trader, "mm-vs-greedy"
        elif r < anchor_greedy_prob + p_frozen and len(trader_pool) > 0:
            opp, mode = trader_pool.sample(rng), "mm-vs-frozen"
        else:
            opp, mode = trader.clone_frozen(), "mm-vs-current"
        stats = collect_episodes(
            env, mm, opp, n_eps, strength, seed,
            learn_mm=True, learn_trader=False, mm_buffer=mm.buffer,
        )
        mm.update()

        # --- Phase B: the informed trader learns against the (frozen) MM -------
        mm_frozen = mm.clone_frozen()
        stats_tr = collect_episodes(
            env, mm_frozen, trader, n_eps, strength, seed + 5000,
            learn_mm=False, learn_trader=True, trader_buffer=trader.buffer,
        )
        trader.update()

        hist["it"].append(it)
        hist["mm_pnl"].append(stats.mm_pnl)
        hist["trader_pnl"].append(stats_tr.trader_pnl)
        hist["spread"].append(stats.mean_spread)
        hist["abs_inv"].append(stats.mean_abs_inventory)
        hist["strength"].append(strength)

        # snapshot into the pools
        if (it + 1) % int(sp["snapshot_every"]) == 0:
            mm_pool.add(mm.clone_frozen())
            trader_pool.add(trader.clone_frozen())

        # periodic evaluation against the fixed strong adversary
        if (it + 1) % int(sp["eval_every"]) == 0 or it == iters - 1:
            randomize_flag = env.randomize_sigma
            env.randomize_sigma = False   # fixed vol for stable checkpoint selection
            ev = collect_episodes(
                env, mm, eval_trader, int(sp["eval_episodes"]), eval_strength,
                base_seed=900_000, learn_mm=False, learn_trader=False, opp_deterministic=True,
            )
            adv = collect_episodes(
                env, mm, trader, int(sp["eval_episodes"]), eval_strength,
                base_seed=950_000, learn_mm=False, learn_trader=False, opp_deterministic=True,
            )
            env.randomize_sigma = randomize_flag
            if ev.mm_pnl > best_mm_pnl:
                best_mm_pnl = ev.mm_pnl
                mm.save(os.path.join(ckpt_dir, "best_mm.pt"))
            mm.save(os.path.join(ckpt_dir, "last_mm.pt"))
            trader.save(os.path.join(ckpt_dir, "last_trader.pt"))
            logger.info(
                f"it {it:03d} [{mode:16s}] str {strength:.2f} | "
                f"train MM {stats.mm_pnl:7.1f} / TR {stats_tr.trader_pnl:7.1f} | "
                f"EVAL vs baseline: MM {ev.mm_pnl:7.1f} TR {ev.trader_pnl:7.1f} "
                f"spread {ev.mean_spread:4.2f} | vs learned-TR: MM {adv.mm_pnl:7.1f} "
                f"TR {adv.trader_pnl:7.1f} | best {best_mm_pnl:7.1f}"
            )
            logger.log_scalars(it, {
                "eval/mm_pnl": ev.mm_pnl, "eval/trader_pnl": ev.trader_pnl,
                "eval/spread": ev.mean_spread, "eval/adv_trader_pnl": adv.trader_pnl,
                "train/strength": strength,
            })
        else:
            logger.info(
                f"it {it:03d} [{mode:16s}] str {strength:.2f} | "
                f"MM {stats.mm_pnl:7.1f} | TR {stats_tr.trader_pnl:7.1f} | "
                f"spread {stats.mean_spread:4.2f} | |inv| {stats.mean_abs_inventory:4.2f}"
            )

    # ensure a best checkpoint always exists
    if not os.path.exists(os.path.join(ckpt_dir, "best_mm.pt")):
        mm.save(os.path.join(ckpt_dir, "best_mm.pt"))

    out_dir = ensure_dir(cfg["eval"]["out_dir"])
    save_line_plot(
        os.path.join(out_dir, "training_curves.png"),
        {"MM PnL": hist["mm_pnl"], "Trader PnL": hist["trader_pnl"]},
        x=hist["it"], xlabel="iteration", ylabel="mean episode PnL",
        title="Self-play training: MM vs informed-trader PnL",
    )
    save_line_plot(
        os.path.join(out_dir, "training_spread.png"),
        {"mean spread": hist["spread"], "signal strength": hist["strength"]},
        x=hist["it"], xlabel="iteration", ylabel="value",
        title="MM spread and curriculum signal strength",
    )
    logger.info(
        f"[self_play] done. best eval MM pnl={best_mm_pnl:.2f}. "
        f"checkpoints in {ckpt_dir}/, curves in {out_dir}/"
    )
    logger.close()


if __name__ == "__main__":
    main()

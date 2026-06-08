"""Train a PPO market maker against a fixed greedy informed trader.

This is the single-agent warm-up / sanity script: the MM learns to capture
spread and control inventory while a *fixed* adversary exploits a strong signal.

Run:
    python -m training.train_mm --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

# Allow `python training/train_mm.py` as well as `-m training.train_mm`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.informed_trader import BaselineTrader
from agents.market_maker import make_mm_agent
from env.l1_market_env import L1MarketEnv
from training.rollout import collect_episodes
from utils.config import add_common_args, config_from_args
from utils.metrics import Logger, ensure_dir
from utils.seeding import seed_everything


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Train MM vs fixed trader"))
    args = parser.parse_args()
    cfg = config_from_args(args)

    seed_everything(int(cfg["seed"]))
    env = L1MarketEnv(cfg)
    mm = make_mm_agent(cfg)
    trader = BaselineTrader(cfg)
    logger = Logger(cfg, run_name="train_mm")

    ts = cfg["train_single"]
    iters = int(ts["iterations"])
    n_eps = int(ts["rollout_episodes"])
    strength = float(ts["signal_strength"])
    ckpt_dir = ensure_dir(cfg["self_play"]["checkpoint_dir"])

    best = -1e18
    logger.info(f"[train_mm] iterations={iters} episodes/iter={n_eps} signal={strength}")
    for it in range(iters):
        stats = collect_episodes(
            env, mm, trader, n_eps, strength, base_seed=1000 + it * n_eps,
            learn_mm=True, learn_trader=False, mm_buffer=mm.buffer,
        )
        upd = mm.update()
        if stats.mm_pnl > best:
            best = stats.mm_pnl
            mm.save(os.path.join(ckpt_dir, "mm_vs_baseline.pt"))
        logger.info(
            f"it {it:03d} | MM pnl {stats.mm_pnl:8.2f} | trader pnl {stats.trader_pnl:8.2f} "
            f"| spread {stats.mean_spread:5.2f} | |inv| {stats.mean_abs_inventory:5.2f} "
            f"| klc {upd['approx_kl']:.4f}"
        )
        logger.log_scalars(it, {
            "mm/pnl": stats.mm_pnl, "trader/pnl": stats.trader_pnl,
            "mm/spread": stats.mean_spread, "mm/abs_inventory": stats.mean_abs_inventory,
        })

    mm.save(os.path.join(ckpt_dir, "last_mm.pt"))
    logger.info(f"[train_mm] done. best MM pnl={best:.2f}. saved to {ckpt_dir}/")
    logger.close()


if __name__ == "__main__":
    main()

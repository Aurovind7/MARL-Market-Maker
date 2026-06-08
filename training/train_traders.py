"""Train PPO informed traders against a fixed Avellaneda-Stoikov market maker.

The mirror of ``train_mm``: the informed trader(s) learn to exploit a fixed MM
using their private signal. Useful to sanity-check that the adversary side can
actually extract PnL (otherwise self-play has no pressure).

Run:
    python -m training.train_traders --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.informed_trader import make_trader_agent
from agents.market_maker import BaselineMM
from env.l1_market_env import L1MarketEnv
from training.rollout import collect_episodes
from utils.config import add_common_args, config_from_args
from utils.metrics import Logger, ensure_dir
from utils.seeding import seed_everything


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Train traders vs fixed MM"))
    args = parser.parse_args()
    cfg = config_from_args(args)

    seed_everything(int(cfg["seed"]))
    env = L1MarketEnv(cfg)
    trader = make_trader_agent(cfg)
    mm = BaselineMM(cfg)
    logger = Logger(cfg, run_name="train_traders")

    ts = cfg["train_single"]
    iters = int(ts["iterations"])
    n_eps = int(ts["rollout_episodes"])
    strength = float(ts["signal_strength"])
    ckpt_dir = ensure_dir(cfg["self_play"]["checkpoint_dir"])

    best = -1e18
    logger.info(f"[train_traders] iterations={iters} episodes/iter={n_eps} signal={strength}")
    for it in range(iters):
        stats = collect_episodes(
            env, mm, trader, n_eps, strength, base_seed=2000 + it * n_eps,
            learn_mm=False, learn_trader=True, trader_buffer=trader.buffer,
        )
        upd = trader.update()
        if stats.trader_pnl > best:
            best = stats.trader_pnl
            trader.save(os.path.join(ckpt_dir, "trader_vs_baseline.pt"))
        logger.info(
            f"it {it:03d} | trader pnl {stats.trader_pnl:8.2f} | MM pnl {stats.mm_pnl:8.2f} "
            f"| spread {stats.mean_spread:5.2f} | klc {upd['approx_kl']:.4f}"
        )
        logger.log_scalars(it, {"trader/pnl": stats.trader_pnl, "mm/pnl": stats.mm_pnl})

    trader.save(os.path.join(ckpt_dir, "last_trader.pt"))
    logger.info(f"[train_traders] done. best trader pnl={best:.2f}. saved to {ckpt_dir}/")
    logger.close()


if __name__ == "__main__":
    main()

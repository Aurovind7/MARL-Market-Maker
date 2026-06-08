"""Evaluate a trained market maker against the baseline.

Compares, over many seeded episodes:
  * BaselineMM (Avellaneda-Stoikov rule) vs the greedy informed trader
  * Trained MM (self-play checkpoint)        vs the greedy informed trader
  * Trained MM                               vs the trained informed trader (if available)

Prints a summary table and writes PnL/spread/inventory plots to ``eval.out_dir``.

Run:
    python -m eval.evaluate_policy --config configs/base.yaml \
        --mm-checkpoint checkpoints/best_mm.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.informed_trader import BaselineTrader
from agents.market_maker import BaselineMM
from eval.common import build_env, load_mm_agent, load_trader_agent, run_many
from utils.config import add_common_args, config_from_args
from utils.metrics import ensure_dir, save_bars, save_hist, save_line_plot, summarize
from utils.seeding import seed_everything


def _agg(records, key: str):
    return summarize([getattr(r, key) for r in records])


def _mean_series(records, arr_key: str) -> float:
    vals = [np.mean(r.as_arrays()[arr_key]) for r in records]
    return float(np.mean(vals))


def evaluate_matchup(env, mm, trader, strength, n, base_seed, name):
    recs = run_many(env, mm, trader, strength, n, base_seed)
    mm_pnl = _agg(recs, "mm_pnl")
    tr_pnl = _agg(recs, "trader_pnl")
    adv = _agg(recs, "adverse_selection")
    spread = _mean_series(recs, "spreads")
    absinv = float(np.mean([np.mean(np.abs(r.as_arrays()["inventories"])) for r in recs]))
    print(
        f"  {name:34s} | MM PnL {mm_pnl['mean']:8.2f} ± {mm_pnl['std']:6.2f} "
        f"| TR PnL {tr_pnl['mean']:8.2f} | spread {spread:5.2f} "
        f"| |inv| {absinv:5.2f} | adv.sel {adv['mean']:8.2f}"
    )
    return recs, {"mm_pnl": mm_pnl, "tr_pnl": tr_pnl, "spread": spread,
                  "absinv": absinv, "adv": adv}


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Evaluate trained MM"))
    parser.add_argument("--mm-checkpoint", type=str, default=None)
    parser.add_argument("--trader-checkpoint", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()
    cfg = config_from_args(args)

    seed_everything(int(cfg["seed"]))
    mm_path = args.mm_checkpoint or cfg["eval"]["mm_checkpoint"]
    tr_path = args.trader_checkpoint or cfg["eval"]["trader_checkpoint"]
    n = int(args.episodes or cfg["eval"]["episodes"])
    strength = float(cfg["eval"]["signal_strength"])
    out_dir = ensure_dir(cfg["eval"]["out_dir"])

    env = build_env(cfg, env_overrides={"randomize_sigma": False})
    baseline_mm = BaselineMM(cfg)
    baseline_tr = BaselineTrader(cfg)
    trained_mm = load_mm_agent(cfg, mm_path)
    trained_tr = load_trader_agent(cfg, tr_path)

    print(f"\n=== Evaluation ({n} episodes, signal_strength={strength}) ===")
    print("  matchup                            | MM PnL              | TR PnL (=MM's loss to informed)")
    base_recs, base_m = evaluate_matchup(env, baseline_mm, baseline_tr, strength, n, 500_000,
                                         "BaselineMM   vs greedy trader")
    trained_recs, trained_m = evaluate_matchup(env, trained_mm, baseline_tr, strength, n, 500_000,
                                               "TrainedMM    vs greedy trader")

    labels = ["BaselineMM\nvs greedy", "TrainedMM\nvs greedy"]
    mm_pnls = [base_m["mm_pnl"]["mean"], trained_m["mm_pnl"]["mean"]]
    spreads = [base_m["spread"], trained_m["spread"]]

    # Exploitability: how much an informed trader extracts against each MM.
    # The key non-exploitability test is the *trained* (sophisticated) adversary.
    base_worst = base_m["tr_pnl"]["mean"]
    trained_worst = trained_m["tr_pnl"]["mean"]
    if trained_tr is not None:
        bvt_recs, bvt_m = evaluate_matchup(env, baseline_mm, trained_tr, strength, n, 500_000,
                                           "BaselineMM   vs TRAINED trader")
        tvt_recs, tvt_m = evaluate_matchup(env, trained_mm, trained_tr, strength, n, 500_000,
                                           "TrainedMM    vs TRAINED trader")
        labels += ["BaselineMM\nvs trained", "TrainedMM\nvs trained"]
        mm_pnls += [bvt_m["mm_pnl"]["mean"], tvt_m["mm_pnl"]["mean"]]
        spreads += [bvt_m["spread"], tvt_m["spread"]]
        base_worst = max(base_m["tr_pnl"]["mean"], bvt_m["tr_pnl"]["mean"])
        trained_worst = max(trained_m["tr_pnl"]["mean"], tvt_m["tr_pnl"]["mean"])

    print("\n  --- Non-exploitability (worst-case informed-trader profit vs each MM; lower = better) ---")
    print(f"  BaselineMM  worst-case exploitability: {base_worst:8.2f}")
    print(f"  TrainedMM   worst-case exploitability: {trained_worst:8.2f}")
    print(f"  => self-play reduced exploitability by {base_worst - trained_worst:+.2f}")
    print(f"\n  MM PnL (vs greedy): baseline {base_m['mm_pnl']['mean']:.1f} "
          f"-> trained {trained_m['mm_pnl']['mean']:.1f}")
    print(f"  Spread (vs greedy): baseline {base_m['spread']:.2f} -> trained {trained_m['spread']:.2f}")

    # ---- plots ----
    save_hist(
        os.path.join(out_dir, "pnl_distribution.png"),
        {"BaselineMM": [r.mm_pnl for r in base_recs],
         "TrainedMM": [r.mm_pnl for r in trained_recs]},
        xlabel="episode MM PnL", title="MM PnL distribution: baseline vs trained",
    )
    save_bars(os.path.join(out_dir, "mm_pnl_bars.png"), labels, mm_pnls,
              ylabel="mean MM PnL", title="Mean MM PnL by matchup")
    save_bars(os.path.join(out_dir, "spread_bars.png"), labels, spreads,
              ylabel="mean quoted spread", title="Equilibrium spread by matchup")

    # example-episode time series (trained MM vs greedy trader)
    ex = trained_recs[0].as_arrays()
    save_line_plot(
        os.path.join(out_dir, "example_quotes.png"),
        {"mid": ex["mids"], "fundamental": ex["fundamentals"]},
        xlabel="step", ylabel="price", title="Example episode: mid vs fundamental (trained MM)",
    )
    save_line_plot(
        os.path.join(out_dir, "example_inventory.png"),
        {"TrainedMM inventory": ex["inventories"],
         "BaselineMM inventory": base_recs[0].as_arrays()["inventories"]},
        xlabel="step", ylabel="MM inventory", title="Example episode: inventory path",
    )
    print(f"\n  Plots written to {out_dir}/")
    print("  (pnl_distribution, mm_pnl_bars, spread_bars, example_quotes, example_inventory)\n")


if __name__ == "__main__":
    main()

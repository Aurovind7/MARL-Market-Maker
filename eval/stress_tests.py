"""Stress tests and emergent-behavior analysis for a trained market maker.

Produces the three required experiment families:

1. **Adversarial stress** -- sweep informed signal strength 0->1 and show the
   MM PnL degradation curve and the informed trader's profit curve.
2. **Spread vs volatility** -- sweep fundamental volatility and show that the
   trained MM widens its equilibrium spread as volatility rises.
3. **Inventory vs skew** -- scatter the MM's chosen reservation offset against
   its inventory, showing the emergent inventory-skewing behavior.

Adverse selection vs signal strength falls out of experiment (1).

Run:
    python -m eval.stress_tests --config configs/base.yaml \
        --mm-checkpoint checkpoints/best_mm.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.informed_trader import BaselineTrader
from eval.common import build_env, load_mm_agent, load_trader_agent, run_many
from utils.config import add_common_args, config_from_args
from utils.metrics import ensure_dir, save_line_plot, save_scatter
from utils.seeding import seed_everything


def _means(records):
    mm = float(np.mean([r.mm_pnl for r in records]))
    tr = float(np.mean([r.trader_pnl for r in records]))
    adv = float(np.mean([r.adverse_selection for r in records]))
    spread = float(np.mean([np.mean(r.as_arrays()["spreads"]) for r in records]))
    return mm, tr, adv, spread


def signal_strength_sweep(cfg, mm, trader, n, out_dir):
    print("\n[1] Adversarial stress: sweeping informed signal strength")
    env = build_env(cfg, env_overrides={"randomize_sigma": False})
    strengths = np.linspace(0.0, 1.0, 6)
    mm_pnls, tr_pnls, advs, spreads = [], [], [], []
    for s in strengths:
        recs = run_many(env, mm, trader, float(s), n, base_seed=600_000)
        mm_p, tr_p, adv, spread = _means(recs)
        mm_pnls.append(mm_p); tr_pnls.append(tr_p); advs.append(adv); spreads.append(spread)
        print(f"  strength {s:.2f} | MM PnL {mm_p:8.2f} | TR PnL {tr_p:8.2f} "
              f"| adv.sel {adv:8.2f} | spread {spread:5.2f}")

    save_line_plot(
        os.path.join(out_dir, "stress_mm_degradation.png"),
        {"MM PnL": mm_pnls, "Informed trader PnL": tr_pnls},
        x=list(strengths), xlabel="informed signal strength", ylabel="mean episode PnL",
        title="Adversarial stress test: MM degradation vs signal strength",
    )
    save_line_plot(
        os.path.join(out_dir, "stress_adverse_selection.png"),
        {"adverse selection cost": advs, "mean spread": spreads},
        x=list(strengths), xlabel="informed signal strength", ylabel="value",
        title="Adverse selection and spread vs signal strength",
    )
    return strengths, mm_pnls, tr_pnls


def volatility_sweep(cfg, mm, trader, n, out_dir):
    print("\n[2] Emergent behavior: spread vs volatility")
    sigmas = list(cfg["eval"].get("vol_sweep", [0.06, 0.10, 0.14, 0.18, 0.22, 0.26]))
    spreads, realized_vols = [], []
    for sig in sigmas:
        env = build_env(cfg, env_overrides={"sigma": sig, "randomize_sigma": False})
        recs = run_many(env, mm, trader, float(cfg["eval"]["signal_strength"]), n, base_seed=700_000)
        spread = float(np.mean([np.mean(r.as_arrays()["spreads"]) for r in recs]))
        rvol = float(np.mean([np.mean(r.as_arrays()["vols"]) for r in recs]))
        spreads.append(spread); realized_vols.append(rvol)
        print(f"  sigma {sig:.2f} | realized vol {rvol:5.2f} | mean spread {spread:5.2f}")

    save_line_plot(
        os.path.join(out_dir, "emergent_spread_vs_vol.png"),
        {"mean quoted spread": spreads},
        x=sigmas, xlabel="fundamental volatility (sigma)", ylabel="mean quoted spread",
        title="Emergent behavior: spread widens with volatility",
    )
    save_scatter(
        os.path.join(out_dir, "emergent_spread_vs_realizedvol.png"),
        realized_vols, spreads, xlabel="realized volatility estimate",
        ylabel="mean quoted spread", title="Spread vs realized volatility", trend=True,
    )
    return sigmas, spreads


def inventory_skew_scatter(cfg, mm, trader, n, out_dir):
    print("\n[3] Emergent behavior: inventory skew")
    env = build_env(cfg, env_overrides={"randomize_sigma": False})
    recs = run_many(env, mm, trader, float(cfg["eval"]["signal_strength"]),
                    max(n, 8), base_seed=800_000)
    inv, off = [], []
    for r in recs:
        a = r.as_arrays()
        inv.extend(a["inventories"].tolist())
        off.extend(a["offsets"].tolist())
    corr = float(np.corrcoef(inv, off)[0, 1]) if len(inv) > 2 else 0.0
    print(f"  corr(inventory, reservation offset) = {corr:+.3f} "
          f"(negative => MM skews quotes against inventory)")
    save_scatter(
        os.path.join(out_dir, "emergent_inventory_skew.png"),
        inv, off, xlabel="MM inventory", ylabel="reservation offset (skew)",
        title=f"Emergent inventory skew (corr={corr:+.2f})", trend=True,
    )
    return corr


def main() -> None:
    parser = add_common_args(argparse.ArgumentParser(description="Stress tests / emergent behavior"))
    parser.add_argument("--mm-checkpoint", type=str, default=None)
    parser.add_argument("--trader-checkpoint", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    cfg = config_from_args(args)

    seed_everything(int(cfg["seed"]))
    mm_path = args.mm_checkpoint or cfg["eval"]["mm_checkpoint"]
    tr_path = args.trader_checkpoint or cfg["eval"]["trader_checkpoint"]
    out_dir = ensure_dir(cfg["eval"]["out_dir"])

    mm = load_mm_agent(cfg, mm_path)
    trader = BaselineTrader(cfg)          # fixed strong adversary for the sweeps
    learned_tr = load_trader_agent(cfg, tr_path)
    n = int(args.episodes)

    print(f"\n=== Stress tests ({n} episodes/point) ===")
    signal_strength_sweep(cfg, mm, trader, n, out_dir)
    volatility_sweep(cfg, mm, trader, n, out_dir)
    inventory_skew_scatter(cfg, mm, trader, n, out_dir)

    if learned_tr is not None:
        print("\n[bonus] Adversarial stress vs the *trained* informed trader")
        signal_strength_sweep(cfg, mm, learned_tr, n, ensure_dir(os.path.join(out_dir, "vs_trained_trader")))

    print(f"\n  Stress-test plots written to {out_dir}/\n")


if __name__ == "__main__":
    main()

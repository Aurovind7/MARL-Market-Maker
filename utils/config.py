"""Configuration: built-in defaults + YAML overrides + CLI overrides.

The full default configuration lives in :func:`default_config` so the system
runs even with no YAML file present. ``configs/base.yaml`` mirrors these values
and is what the documented commands load.
"""
from __future__ import annotations

import argparse
import copy
from typing import Any, Dict

try:
    import yaml  # type: ignore
    _HAS_YAML = True
except Exception:  # pragma: no cover - yaml is in requirements
    _HAS_YAML = False


def default_config() -> Dict[str, Any]:
    """Return the complete default configuration as a nested dict."""
    return {
        "seed": 0,
        "env": {
            "init_price": 100.0,
            "sigma": 0.16,          # fundamental momentum-innovation vol (eval / fixed)
            "randomize_sigma": True,  # per-episode vol randomization during training
            "sigma_min": 0.06,
            "sigma_max": 0.35,
            "normalize_reward_by_vol": True,  # equal-weight vol regimes in PPO gradient
            "phi": 0.0,             # fundamental mean-reversion to init_price
            "momentum_rho": 0.8,    # AR(1) drift persistence (informed's predictable edge)
            "kappa": 0.2,           # speed mid chases fundamental (price discovery)
            "impact": 0.05,         # Kyle-lambda price impact per unit net flow
            "n_informed": 1,        # number of informed traders (1-3)
            "max_steps": 256,
            "delta_min": 0.05,      # min MM half-spread
            "delta_max": 5.0,       # max MM half-spread
            "skew_max": 3.0,        # max reservation-price offset magnitude
            "inventory_penalty": 0.02,        # MM risk aversion coefficient (* q^2)
            "trader_inventory_penalty": 0.0,  # optional trader risk penalty
            "baseline_half_spread": 1.6,      # constant spread of the naive baseline MM
            "noise_intensity": 1.2,           # uninformed (liquidity) flow scale
            "liquidity_scale": 1.3,           # decay length of noise flow vs quote distance
            "max_trade_size": 2.0,            # max informed trade size per step
            "signal_strength": 1.0,           # default; overridden by curriculum
            "signal_base_noise": 1.5,         # signal noise std at strength 0
            # normalization scales (shared by env observations and baselines)
            "max_inventory": 30.0,
            "max_trader_inventory": 30.0,
            "price_scale": 10.0,
            "vol_scale": 0.15,      # small -> volatility estimate is a salient MM input
            "ofi_scale": 2.0,
            "signal_scale": 2.0,
            "vol_beta": 0.1,        # EMA factor for volatility estimate
            "ofi_beta": 0.1,        # EMA factor for order-flow-imbalance estimate
            "reward_scale_mm": 1.0,
            "reward_scale_trader": 1.0,
        },
        "ppo": {
            "hidden": [64, 64],
            "lr": 3.0e-4,
            "gamma": 0.99,
            "lam": 0.95,
            "clip": 0.2,
            "epochs": 10,
            "minibatch_size": 256,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "log_std_init": -0.5,
            "init_half_spread": 1.5,   # actor bias so the MM starts quoting a sane spread
        },
        "self_play": {
            "iterations": 50,
            "rollout_episodes": 8,
            "anchor_greedy_prob": 0.5,  # prob the MM trains vs the strong greedy adversary
            "p_frozen": 0.25,          # prob the MM faces a frozen pool opponent
            "snapshot_every": 5,
            "pool_size": 5,
            "eval_every": 5,
            "eval_episodes": 10,
            "curriculum_start": 0.2,
            "curriculum_end": 1.0,
            "curriculum_frac": 0.7,    # reach full strength at this fraction of run
            "checkpoint_dir": "checkpoints",
        },
        "train_single": {           # used by train_mm.py / train_traders.py
            "iterations": 30,
            "rollout_episodes": 8,
            "signal_strength": 1.0,
        },
        "eval": {
            "signal_strength": 1.0,
            "vol_sweep": [0.06, 0.12, 0.18, 0.24, 0.30, 0.35],
            "episodes": 50,
            "out_dir": "eval_outputs",
            "mm_checkpoint": "checkpoints/best_mm.pt",
            "trader_checkpoint": "checkpoints/last_trader.pt",
        },
        "log": {
            "tensorboard": False,
            "log_dir": "runs",
            "verbose": True,
        },
    }


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | None = None, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Load defaults, then merge YAML (if given), then explicit overrides."""
    cfg = default_config()
    if path:
        if not _HAS_YAML:
            raise RuntimeError("pyyaml is required to load a YAML config file")
        with open(path, "r", encoding="utf-8") as f:
            file_cfg = yaml.safe_load(f) or {}
        _deep_update(cfg, file_cfg)
    if overrides:
        _deep_update(cfg, overrides)
    return cfg


def _coerce(value: str) -> Any:
    """Best-effort parse of a CLI string into int/float/bool/str."""
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def apply_dot_overrides(cfg: Dict[str, Any], pairs: list[str]) -> Dict[str, Any]:
    """Apply ``section.key=value`` overrides (e.g. ``env.sigma=0.8``)."""
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Override must be key=value, got: {pair}")
        key, raw = pair.split("=", 1)
        parts = key.split(".")
        node = cfg
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(raw)
    return cfg


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach ``--config``, ``--seed`` and ``--set`` arguments to a parser."""
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="k.k=v",
        help="Dot-path config overrides, e.g. env.sigma=0.8 self_play.iterations=60",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(getattr(args, "config", None))
    if getattr(args, "set", None):
        apply_dot_overrides(cfg, args.set)
    if getattr(args, "seed", None) is not None:
        cfg["seed"] = args.seed
    return cfg


def deep_copy(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(cfg)

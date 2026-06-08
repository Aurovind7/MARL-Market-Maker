"""Metrics aggregation, lightweight logging, and plotting helpers.

Plotting uses the non-interactive Agg backend so figures are written to disk
without a display (important for headless / CI runs).
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def summarize(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


def moving_average(x: Sequence[float], window: int = 10) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 1:
        return x
    window = max(1, min(window, len(x)))
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


class Logger:
    """Console logger with optional TensorBoard mirroring."""

    def __init__(self, cfg: Dict, run_name: str = "run"):
        self.verbose = bool(cfg.get("log", {}).get("verbose", True))
        self.tb = None
        if cfg.get("log", {}).get("tensorboard", False):
            try:
                from torch.utils.tensorboard import SummaryWriter
                log_dir = os.path.join(cfg["log"].get("log_dir", "runs"), run_name)
                self.tb = SummaryWriter(log_dir=log_dir)
            except Exception as exc:  # pragma: no cover
                print(f"[logger] TensorBoard unavailable ({exc}); console only.")

    def log_scalars(self, step: int, scalars: Dict[str, float]) -> None:
        if self.tb is not None:
            for k, v in scalars.items():
                self.tb.add_scalar(k, v, step)

    def info(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()


# ----------------------------------------------------------------- plotting
def save_line_plot(path: str, series: Dict[str, Sequence[float]], x: Optional[Sequence[float]] = None,
                   xlabel: str = "", ylabel: str = "", title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, y in series.items():
        y = np.asarray(y, dtype=np.float64)
        xs = np.asarray(x) if x is not None else np.arange(len(y))
        ax.plot(xs, y, label=label, linewidth=1.6)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if len(series) > 1:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_scatter(path: str, x: Sequence[float], y: Sequence[float],
                 xlabel: str = "", ylabel: str = "", title: str = "",
                 trend: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(x, y, s=8, alpha=0.35, edgecolors="none")
    if trend and len(x) > 2:
        coef = np.polyfit(x, y, 1)
        xs = np.linspace(min(x), max(x), 50)
        ax.plot(xs, np.polyval(coef, xs), color="crimson", linewidth=2.0,
                label=f"fit: slope={coef[0]:.3f}")
        ax.legend()
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_hist(path: str, data: Dict[str, Sequence[float]], bins: int = 30,
              xlabel: str = "", title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, vals in data.items():
        ax.hist(vals, bins=bins, alpha=0.5, label=label, density=True)
    ax.set_xlabel(xlabel); ax.set_ylabel("density"); ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_bars(path: str, labels: Sequence[str], values: Sequence[float],
              ylabel: str = "", title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(labels)))
    ax.bar(labels, values, color=colors)
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

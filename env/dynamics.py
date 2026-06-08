"""Price dynamics and microstructure signal generation.

This module isolates the stochastic processes that drive the market:

* :class:`FundamentalProcess` -- the latent "true" value ``v`` (Kyle's
  fundamental), a random walk with optional mean reversion.
* :class:`MidPriceModel` -- the observable mid ``m`` that lags the fundamental
  and is pushed by order flow. The gap ``v - m`` is the mispricing that
  informed traders exploit and that creates adverse selection for the MM.
* :func:`informed_signal` -- a noisy private observation of the mispricing
  (Glosten-Milgrom informed signal); noise shrinks as ``signal_strength`` -> 1.
* :class:`Estimators` -- causal EMA estimators of volatility and order-flow
  imbalance, observable by the agents.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FundamentalProcess:
    """Latent fundamental value with persistent (AR(1)) momentum.

    ``mom_{t+1} = rho * mom_t + sigma * z`` and ``v_{t+1} = v_t + mom_{t+1}``.

    With ``rho = 0`` this is exactly a random walk with per-step volatility
    ``sigma`` (the simplest case). With ``rho > 0`` the price increments are
    autocorrelated: there is a *predictable drift* (``mom``). An informed trader
    who observes the drift knows where the price is heading -- a genuine,
    Kyle-style information edge that the market maker (who sees only the lagging
    mid) cannot fully neutralize with spread alone. That is what produces real
    adverse selection and a volatility-dependent equilibrium spread.
    """

    init_price: float
    sigma: float
    phi: float = 0.0  # mean-reversion strength toward init_price
    rho: float = 0.0  # momentum persistence (0 => pure random walk)
    mom: float = 0.0  # current drift (internal state)

    def reset(self) -> None:
        self.mom = 0.0

    def step(self, v: float, rng: np.random.Generator) -> float:
        self.mom = self.rho * self.mom + self.sigma * rng.standard_normal()
        pull = -self.phi * (v - self.init_price)
        return float(v + self.mom + pull)

    def forward_value(self, v: float) -> float:
        """Expected long-run fundamental given the current drift (what the
        informed trader's signal is about)."""
        if self.rho <= 0.0:
            return float(v)
        # v already reflects mom_t; remaining expected drift = mom * rho/(1-rho).
        return float(v + self.mom * self.rho / (1.0 - self.rho))


@dataclass
class MidPriceModel:
    """Observable mid price: chases the fundamental and absorbs order-flow impact.

    ``m_{t+1} = m_t + kappa * (v_{t+1} - m_t) + impact * net_flow``

    The ``kappa`` term is price discovery (the mid converges to the
    fundamental); the ``impact`` term is Kyle's lambda (net buying pushes the
    price up). Both terms are how an informed trade gets paid: the trade moves
    the mid in the trader's favour right after the fill -- i.e. the MM's
    adverse selection cost.
    """

    kappa: float
    impact: float

    def update(self, m: float, v_next: float, net_flow: float) -> float:
        m_next = m + self.kappa * (v_next - m) + self.impact * net_flow
        return float(max(m_next, 1e-6))


def informed_signal(
    mispricing: float,
    signal_strength: float,
    base_noise: float,
    rng: np.random.Generator,
) -> float:
    """Noisy private observation of the mispricing ``d = v - m``.

    At ``signal_strength = 1`` the trader observes ``d`` exactly; at
    ``signal_strength = 0`` the observation is buried in Gaussian noise of std
    ``base_noise``. This is the lever the adversarial curriculum ramps up.
    """
    noise_std = base_noise * (1.0 - float(np.clip(signal_strength, 0.0, 1.0)))
    noise = noise_std * rng.standard_normal() if noise_std > 0 else 0.0
    return float(mispricing + noise)


@dataclass
class Estimators:
    """Causal EMA estimators of realized volatility and order-flow imbalance."""

    vol_beta: float
    ofi_beta: float
    vol_est: float = 0.0
    ofi_est: float = 0.0

    def reset(self, vol0: float) -> None:
        self.vol_est = float(vol0)
        self.ofi_est = 0.0

    def update(self, dm: float, net_flow: float) -> None:
        self.vol_est = (1 - self.vol_beta) * self.vol_est + self.vol_beta * abs(dm)
        self.ofi_est = (1 - self.ofi_beta) * self.ofi_est + self.ofi_beta * net_flow

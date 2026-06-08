"""Level-1 order book: quote construction and trade execution.

The MM posts a single bid/ask quote around its reference price (the mid),
shifted by a reservation offset (inventory skew) and widened by a half-spread.
Counterparties (uninformed/noise flow and informed traders) either lift the
ask (buy from the MM) or hit the bid (sell to the MM). This module computes the
quotes and matches incoming orders, returning the resulting cash/inventory
deltas for every participant.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


def compute_quotes(mid: float, reservation_offset: float, half_spread: float):
    """Return ``(bid, ask)`` for a level-1 quote.

    ``reservation_offset`` shifts both quotes (Avellaneda-Stoikov reservation
    price / inventory skew); ``half_spread`` sets their distance from it.
    """
    center = mid + reservation_offset
    bid = center - half_spread
    ask = center + half_spread
    return float(bid), float(ask)


@dataclass
class NoiseTrader:
    """Uninformed, *price-sensitive* two-sided liquidity flow.

    The MM's source of spread profit -- but the volume that lifts the ask / hits
    the bid decays exponentially with how far that quote sits from the mid. This
    is what creates the market maker's central tradeoff: a wider spread earns
    more per trade but attracts less volume, and skewing the quotes routes flow
    to one side (the lever the MM uses to control inventory).
    """

    intensity: float
    liquidity_scale: float = 1.0

    def generate(self, rng: np.random.Generator, ask_dist: float, bid_dist: float):
        # ask_dist = ask - mid, bid_dist = mid - bid (both >= 0 for a normal quote).
        buy_fill = np.exp(-max(ask_dist, 0.0) / self.liquidity_scale)
        sell_fill = np.exp(-max(bid_dist, 0.0) / self.liquidity_scale)
        buy = self.intensity * abs(rng.standard_normal()) * buy_fill
        sell = self.intensity * abs(rng.standard_normal()) * sell_fill
        return float(buy), float(sell)


@dataclass
class Fills:
    """Aggregated outcome of one matching step."""

    mm_cash_delta: float
    mm_inventory_delta: float
    net_flow: float                      # buys - sells (signed pressure on price)
    total_buys: float
    total_sells: float
    trader_cash_delta: Dict[int, float]
    trader_inventory_delta: Dict[int, float]


def execute(
    bid: float,
    ask: float,
    informed_orders: List[float],
    noise_buy: float,
    noise_sell: float,
) -> Fills:
    """Match all incoming orders against the MM's quote.

    ``informed_orders[i] > 0`` means trader ``i`` buys that quantity at the ask;
    ``< 0`` means it sells ``|qty|`` at the bid. Noise flow is split into a buy
    leg (lifts ask) and a sell leg (hits bid). The MM is the counterparty to
    everything: it sells the aggregate buy volume at its ask and buys the
    aggregate sell volume at its bid.
    """
    trader_cash_delta: Dict[int, float] = {}
    trader_inventory_delta: Dict[int, float] = {}

    informed_buys = 0.0
    informed_sells = 0.0
    for i, qty in enumerate(informed_orders):
        if qty > 0:  # trader buys at ask
            informed_buys += qty
            trader_cash_delta[i] = -ask * qty
            trader_inventory_delta[i] = qty
        elif qty < 0:  # trader sells at bid
            informed_sells += -qty
            trader_cash_delta[i] = -bid * qty  # qty<0 -> +bid*|qty|
            trader_inventory_delta[i] = qty
        else:
            trader_cash_delta[i] = 0.0
            trader_inventory_delta[i] = 0.0

    total_buys = informed_buys + max(noise_buy, 0.0)
    total_sells = informed_sells + max(noise_sell, 0.0)

    # MM sells total_buys at ask, buys total_sells at bid.
    mm_cash_delta = ask * total_buys - bid * total_sells
    mm_inventory_delta = total_sells - total_buys
    net_flow = total_buys - total_sells

    return Fills(
        mm_cash_delta=float(mm_cash_delta),
        mm_inventory_delta=float(mm_inventory_delta),
        net_flow=float(net_flow),
        total_buys=float(total_buys),
        total_sells=float(total_sells),
        trader_cash_delta=trader_cash_delta,
        trader_inventory_delta=trader_inventory_delta,
    )

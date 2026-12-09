"""Implementation shortfall (Perold 1988) and slippage measures.

For a BUY of X shares with arrival mid-price P0:

* arrival cost      = X * P0
* execution cost    = sum(price_t * shares_t)
* implementation shortfall = execution cost - arrival cost ($),
  or the same divided by arrival cost in basis points.
* VWAP slippage     = average execution price - market VWAP ($/share),
  or in basis points vs the market VWAP.

Positive shortfall means the buy cost more than the arrival price.
"""

from __future__ import annotations

import numpy as np


def arrival_cost(total_shares: float, arrival_price: float) -> float:
    if total_shares <= 0:
        raise ValueError("total_shares must be positive")
    if arrival_price < 0:
        raise ValueError("arrival_price must be non-negative")
    return total_shares * arrival_price


def average_execution_price(exec_prices: np.ndarray, shares: np.ndarray) -> float:
    prices = np.asarray(exec_prices, dtype=float)
    qty = np.asarray(shares, dtype=float)
    if prices.shape != qty.shape or qty.sum() <= 0:
        raise ValueError("exec_prices and shares must match and shares must sum > 0")
    return float(np.sum(prices * qty) / qty.sum())


def implementation_shortfall(
    exec_prices: np.ndarray,
    shares: np.ndarray,
    arrival_price: float,
    in_bps: bool = False,
) -> float:
    """Execution cost minus arrival cost ($, or bps of arrival cost)."""
    prices = np.asarray(exec_prices, dtype=float)
    qty = np.asarray(shares, dtype=float)
    if prices.shape != qty.shape:
        raise ValueError("exec_prices and shares must have the same shape")
    total = qty.sum()
    if total <= 0:
        raise ValueError("shares must sum to a positive total")
    shortfall = float(np.sum(prices * qty) - total * arrival_price)
    if in_bps:
        base = arrival_cost(total, arrival_price)
        return shortfall / base * 10_000 if base > 0 else 0.0
    return shortfall


def market_vwap(mid_prices: np.ndarray, volumes: np.ndarray) -> float:
    prices = np.asarray(mid_prices, dtype=float)
    vols = np.asarray(volumes, dtype=float)
    if prices.shape != vols.shape or vols.sum() <= 0:
        raise ValueError("mid_prices and volumes must match and volumes must sum > 0")
    return float(np.sum(prices * vols) / vols.sum())


def vwap_slippage(
    exec_prices: np.ndarray,
    shares: np.ndarray,
    mid_prices: np.ndarray,
    volumes: np.ndarray,
    in_bps: bool = False,
) -> float:
    """Average execution price minus market VWAP ($/share, or bps)."""
    avg = average_execution_price(exec_prices, shares)
    vwap = market_vwap(mid_prices, volumes)
    slip = avg - vwap
    return slip / vwap * 10_000 if in_bps and vwap > 0 else slip

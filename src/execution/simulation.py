"""Execution simulation harness.

A parent order is walked step by step through a price path. At each
step the child order pays mid + permanent impact from everything
traded before + temporary impact of its own rate. Price paths are
synthetic GBM by default; see data.py for an optional real-data
loader. Volume profiles are U-shaped (heavy open/close), as in real
equity markets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .impact import ImpactParams, execution_price
from .shortfall import implementation_shortfall, vwap_slippage


@dataclass
class ExecutionResult:
    strategy: str
    total_shares: float
    total_cost: float
    avg_price: float
    arrival_price: float
    shortfall: float
    shortfall_bps: float
    vwap_slippage: float
    exec_prices: np.ndarray
    schedule: np.ndarray

    def as_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "total_shares": self.total_shares,
            "total_cost": self.total_cost,
            "avg_price": self.avg_price,
            "arrival_price": self.arrival_price,
            "shortfall": self.shortfall,
            "shortfall_bps": self.shortfall_bps,
            "vwap_slippage": self.vwap_slippage,
        }


def gbm_price_path(
    s0: float,
    n_steps: int,
    mu: float = 0.0,
    sigma: float = 0.003,
    seed: int = 0,
) -> np.ndarray:
    """Synthetic mid-price path: geometric Brownian motion, N+1 prices."""
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    rng = np.random.default_rng(seed)
    shocks = rng.normal(0.0, sigma, size=n_steps)
    log_returns = (mu - 0.5 * sigma**2) + shocks
    return s0 * np.exp(np.concatenate([[0.0], np.cumsum(log_returns)]))


def synthetic_volume_profile(n_steps: int, seed: int = 0, base: float = 100_000.0) -> np.ndarray:
    """U-shaped intraday volume: heavy at open and close, light midday."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_steps)
    shape = 0.6 + 1.4 * (t - 0.5) ** 2  # ~2.0 at the ends, 0.6 midday
    noise = rng.uniform(0.85, 1.15, size=n_steps)
    return base * shape * noise


def simulate_execution(
    strategy_name: str,
    schedule: np.ndarray,
    mid_prices: np.ndarray,
    volumes: np.ndarray,
    params: ImpactParams,
    use_sqrt: bool = False,
) -> ExecutionResult:
    """Walk a schedule through a price path with market impact."""
    sched = np.asarray(schedule, dtype=float)
    mids = np.asarray(mid_prices, dtype=float)
    vols = np.asarray(volumes, dtype=float)
    if len(sched) != len(vols) or len(mids) != len(vols) + 1:
        raise ValueError("schedule/volumes must have N entries and mid_prices N+1")
    if np.any(sched < 0):
        raise ValueError("schedule must be non-negative")
    total = float(sched.sum())
    if total <= 0:
        raise ValueError("schedule must sum to a positive total")
    arrival = float(mids[0])
    exec_prices = np.zeros(len(sched))
    cum_before = 0.0
    for i, qty in enumerate(sched):
        exec_prices[i] = execution_price(mids[i], cum_before, qty, params, use_sqrt=use_sqrt)
        cum_before += qty
    cost = float(np.sum(exec_prices * sched))
    avg = cost / total
    return ExecutionResult(
        strategy=strategy_name,
        total_shares=total,
        total_cost=cost,
        avg_price=avg,
        arrival_price=arrival,
        shortfall=implementation_shortfall(exec_prices, sched, arrival),
        shortfall_bps=implementation_shortfall(exec_prices, sched, arrival, in_bps=True),
        vwap_slippage=vwap_slippage(exec_prices, sched, mids[:-1], vols),
        exec_prices=exec_prices,
        schedule=sched,
    )

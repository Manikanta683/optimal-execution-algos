"""Head-to-head cost comparison: every strategy on the same orders.

Each strategy trades the identical parent order over the identical
price path and volume profile, so cost differences come only from the
schedule (and the impact it generates), not from different market
conditions.
"""

from __future__ import annotations

import numpy as np

from .almgren_chriss import efficient_frontier
from .impact import ImpactParams
from .simulation import ExecutionResult, simulate_execution
from .strategies import ac_schedule, pov_schedule, twap_schedule, vwap_schedule

STRATEGIES = ("TWAP", "VWAP", "POV-10%", "AC-lam=1e-6", "AC-lam=1e-4")


def compare_strategies(
    total_shares: float,
    mid_prices: np.ndarray,
    volumes: np.ndarray,
    params: ImpactParams,
    sigma: float,
    eta: float,
    use_sqrt: bool = False,
) -> list[ExecutionResult]:
    """Run the standard strategy set on one order; returns results
    sorted by implementation shortfall, cheapest first."""
    n_steps = len(volumes)
    schedules = {
        "TWAP": twap_schedule(total_shares, n_steps),
        "VWAP": vwap_schedule(total_shares, volumes),
        "POV-10%": pov_schedule(total_shares, volumes, 0.10),
        "AC-lam=1e-6": ac_schedule(total_shares, n_steps, 1e-6, sigma, eta),
        "AC-lam=1e-4": ac_schedule(total_shares, n_steps, 1e-4, sigma, eta),
    }
    results = [
        simulate_execution(name, sched, mid_prices, volumes, params, use_sqrt=use_sqrt)
        for name, sched in schedules.items()
    ]
    return sorted(results, key=lambda r: r.shortfall)


def compare_many_orders(
    orders: list[float],
    mid_prices: np.ndarray,
    volumes: np.ndarray,
    params: ImpactParams,
    sigma: float,
    eta: float,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Shortfall (bps) per strategy across several order sizes.

    The same price path is reused for every order size, so the
    comparison isolates how each strategy's cost scales with size.
    """
    out: dict[str, list[float]] = {name: [] for name in STRATEGIES}
    for size in orders:
        for res in compare_strategies(size, mid_prices, volumes, params, sigma, eta):
            out[res.strategy].append(res.shortfall_bps)
    return out


def frontier_table(
    total_shares: float,
    n_steps: int,
    sigma: float,
    eta: float,
    gamma: float,
    lam_values: list[float],
) -> list[dict]:
    """Almgren-Chriss efficient frontier as a plain table."""
    return efficient_frontier(total_shares, n_steps, sigma, eta, gamma, lam_values)

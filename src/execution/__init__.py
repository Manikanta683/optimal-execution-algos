"""Optimal execution algorithms: Almgren-Chriss, TWAP, VWAP and POV.

Implements the standard execution-cost model — permanent + temporary
market impact, the square-root impact law — and measures the cost of
each strategy with implementation shortfall against the arrival price.
"""

from .impact import ImpactParams, permanent_impact, temporary_impact, sqrt_impact
from .strategies import twap_schedule, vwap_schedule, pov_schedule, ac_schedule
from .almgren_chriss import (
    ac_trajectory,
    ac_expected_cost,
    ac_variance,
    efficient_frontier,
)
from .shortfall import (
    implementation_shortfall,
    vwap_slippage,
    arrival_cost,
    average_execution_price,
)
from .simulation import (
    simulate_execution,
    ExecutionResult,
    gbm_price_path,
    synthetic_volume_profile,
)
from .comparison import compare_many_orders, compare_strategies, frontier_table

__all__ = [
    "ImpactParams",
    "permanent_impact",
    "temporary_impact",
    "sqrt_impact",
    "twap_schedule",
    "vwap_schedule",
    "pov_schedule",
    "ac_schedule",
    "ac_trajectory",
    "ac_expected_cost",
    "ac_variance",
    "efficient_frontier",
    "implementation_shortfall",
    "vwap_slippage",
    "arrival_cost",
    "average_execution_price",
    "simulate_execution",
    "ExecutionResult",
    "gbm_price_path",
    "synthetic_volume_profile",
    "compare_strategies",
    "compare_many_orders",
    "frontier_table",
]

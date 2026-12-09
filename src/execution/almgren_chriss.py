"""Almgren-Chriss (2001) optimal execution.

Buy X shares over T = N steps. The trader chooses a trading
trajectory x(t) (shares remaining) to trade off expected cost against
variance. With linear permanent impact gamma, linear temporary impact
eta, per-step volatility sigma and risk aversion lam, the optimal
trajectory is

    x(t) = X * sinh(kappa * (T - t)) / sinh(kappa * T),
    kappa = sqrt(lam * sigma**2 / eta).

lam = 0 gives kappa = 0 and the linear (TWAP) trajectory. Higher lam
front-loads trading: pay more impact now to cut exposure to price
risk. Expected cost and variance are computed by walking the discrete
trajectory through the impact model, so E and Var are consistent with
the simulator in simulation.py.
"""

from __future__ import annotations

import numpy as np


def kappa(lam: float, sigma: float, eta: float) -> float:
    """Urgency parameter kappa = sqrt(lam * sigma^2 / eta)."""
    if lam < 0:
        raise ValueError("risk aversion lam must be non-negative")
    if sigma < 0 or eta <= 0:
        raise ValueError("sigma must be non-negative and eta > 0")
    return float(np.sqrt(lam * sigma**2 / eta))


def ac_trajectory(total_shares: float, n_steps: int, lam: float, sigma: float, eta: float) -> np.ndarray:
    """Remaining shares at the start of each of ``n_steps`` steps plus 0.

    Returns an array of length n_steps + 1: x[0] = X, x[-1] = 0.
    lam = 0 returns the linear TWAP trajectory exactly.
    """
    if total_shares <= 0:
        raise ValueError("total_shares must be positive")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    k = kappa(lam, sigma, eta)
    t = np.arange(n_steps + 1, dtype=float)  # step index 0..N
    if k == 0.0:
        return total_shares * (1.0 - t / n_steps)
    return total_shares * np.sinh(k * (n_steps - t)) / np.sinh(k * n_steps)


def _trade_schedule(trajectory: np.ndarray) -> np.ndarray:
    return -np.diff(trajectory)


def ac_expected_cost(
    total_shares: float,
    n_steps: int,
    lam: float,
    sigma: float,
    eta: float,
    gamma: float,
    mid0: float = 0.0,
) -> float:
    """Expected execution cost ABOVE the arrival-price cost.

    Walks the optimal trajectory: at each step the permanent cost is
    gamma * (shares traded before) * shares traded now and the
    temporary cost is eta * rate * shares traded now (rate = shares
    per step). mid0 cancels out, so it is accepted only for clarity
    and defaults to 0.
    """
    traj = ac_trajectory(total_shares, n_steps, lam, sigma, eta)
    trades = _trade_schedule(traj)
    cum_before = np.concatenate([[0.0], np.cumsum(trades)[:-1]])
    permanent = gamma * cum_before * trades
    temporary = eta * trades * trades
    return float(np.sum(permanent + temporary))


def ac_variance(total_shares: float, n_steps: int, lam: float, sigma: float, eta: float) -> float:
    """Variance of the execution cost: sigma^2 * sum(x_t^2) over steps.

    The position held during step t is the remaining shares at the
    start of that step, so variance accumulates with the square of
    the inventory still to trade.
    """
    traj = ac_trajectory(total_shares, n_steps, lam, sigma, eta)
    holdings = traj[:-1]  # shares still held during each step
    return float(sigma**2 * np.sum(holdings**2))


def efficient_frontier(
    total_shares: float,
    n_steps: int,
    sigma: float,
    eta: float,
    gamma: float,
    lam_values: list[float],
) -> list[dict]:
    """(Expected cost, std dev) of the optimal trajectory per lam.

    Returns one dict per lam value, in the order given:
    {"lam": ..., "expected_cost": ..., "std": ...}. Expected cost is
    non-decreasing in lam and std is non-increasing in lam.
    """
    points = []
    for lam in lam_values:
        e = ac_expected_cost(total_shares, n_steps, lam, sigma, eta, gamma)
        v = ac_variance(total_shares, n_steps, lam, sigma, eta)
        points.append({"lam": lam, "expected_cost": e, "std": float(np.sqrt(v))})
    return points

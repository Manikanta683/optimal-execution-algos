"""Child-order schedules: how a parent order is split across steps.

Every function returns an array of length ``n_steps`` of shares to
trade in each step, summing exactly to ``total_shares`` (up to
floating-point rounding, corrected on the last step).
"""

from __future__ import annotations

import numpy as np

from .almgren_chriss import ac_trajectory


def _check(total_shares: float, n_steps: int) -> None:
    if total_shares <= 0:
        raise ValueError("total_shares must be positive")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")


def _fix_rounding(schedule: np.ndarray, total_shares: float) -> np.ndarray:
    schedule = schedule.astype(float)
    schedule[-1] += total_shares - schedule.sum()
    return schedule


def twap_schedule(total_shares: float, n_steps: int) -> np.ndarray:
    """Equal size in every step."""
    _check(total_shares, n_steps)
    return _fix_rounding(np.full(n_steps, total_shares / n_steps), total_shares)


def vwap_schedule(total_shares: float, volume_profile: np.ndarray) -> np.ndarray:
    """Trade in proportion to the expected market volume profile.

    ``volume_profile`` is a non-negative array (one entry per step);
    it is normalised, so any scale works. Steps with zero expected
    volume get zero shares.
    """
    if total_shares <= 0:
        raise ValueError("total_shares must be positive")
    profile = np.asarray(volume_profile, dtype=float)
    if profile.ndim != 1 or len(profile) == 0:
        raise ValueError("volume_profile must be a non-empty 1-D array")
    if np.any(profile < 0) or profile.sum() <= 0:
        raise ValueError("volume_profile must be non-negative with positive total")
    return _fix_rounding(total_shares * profile / profile.sum(), total_shares)


def pov_schedule(
    total_shares: float,
    market_volumes: np.ndarray,
    participation: float,
) -> np.ndarray:
    """Percentage-of-volume: trade ``participation`` of market volume
    each step until the order is done.

    If the order is not finished by the last step, the remainder is
    traded in the final step. ``participation`` must be in (0, 1].
    """
    _check(total_shares, len(market_volumes))
    if not 0 < participation <= 1:
        raise ValueError("participation must be in (0, 1]")
    volumes = np.asarray(market_volumes, dtype=float)
    if np.any(volumes < 0):
        raise ValueError("market_volumes must be non-negative")
    schedule = np.zeros(len(volumes))
    remaining = total_shares
    for i, vol in enumerate(volumes):
        if remaining <= 0:
            break
        if i == len(volumes) - 1:
            schedule[i] = remaining
        else:
            schedule[i] = min(participation * vol, remaining)
        remaining -= schedule[i]
    return schedule


def ac_schedule(
    total_shares: float, n_steps: int, lam: float, sigma: float, eta: float
) -> np.ndarray:
    """Almgren-Chriss optimal schedule: differences of the trajectory."""
    _check(total_shares, n_steps)
    traj = ac_trajectory(total_shares, n_steps, lam, sigma, eta)
    return _fix_rounding(-np.diff(traj), total_shares)

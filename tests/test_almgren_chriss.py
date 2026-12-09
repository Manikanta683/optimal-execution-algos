import numpy as np
import pytest

from execution.almgren_chriss import (
    ac_expected_cost,
    ac_trajectory,
    ac_variance,
    efficient_frontier,
    kappa,
)


def test_kappa_zero_risk_aversion_is_zero():
    assert kappa(0.0, sigma=0.3, eta=1e-6) == 0.0


def test_kappa_increases_with_risk_aversion_and_vol():
    assert kappa(1e-4, 0.3, 1e-6) > kappa(1e-6, 0.3, 1e-6)
    assert kappa(1e-6, 0.6, 1e-6) > kappa(1e-6, 0.3, 1e-6)


def test_kappa_rejects_negative_lam():
    with pytest.raises(ValueError):
        kappa(-1e-6, 0.3, 1e-6)


def test_trajectory_starts_at_X_and_ends_at_zero():
    traj = ac_trajectory(10_000, 10, lam=1e-5, sigma=0.3, eta=1e-6)
    assert len(traj) == 11
    assert traj[0] == pytest.approx(10_000)
    assert traj[-1] == pytest.approx(0.0, abs=1e-6)


def test_trajectory_is_monotone_decreasing():
    traj = ac_trajectory(10_000, 20, lam=1e-4, sigma=0.3, eta=1e-6)
    assert np.all(np.diff(traj) < 0)


def test_trajectory_lam_zero_is_linear_twap():
    traj = ac_trajectory(10_000, 10, lam=0.0, sigma=0.3, eta=1e-6)
    assert traj == pytest.approx(np.linspace(10_000, 0, 11))


def test_trajectory_front_loads_more_as_lam_rises():
    low = ac_trajectory(10_000, 10, lam=1e-7, sigma=0.3, eta=1e-6)
    high = ac_trajectory(10_000, 10, lam=1e-3, sigma=0.3, eta=1e-6)
    # First step trades more under high risk aversion.
    assert (low[0] - low[1]) < (high[0] - high[1])
    # And less inventory remains halfway through.
    assert high[5] < low[5]


def test_trajectory_rejects_bad_inputs():
    with pytest.raises(ValueError):
        ac_trajectory(0, 10, 1e-6, 0.3, 1e-6)
    with pytest.raises(ValueError):
        ac_trajectory(1000, 0, 1e-6, 0.3, 1e-6)


def test_expected_cost_lam_zero_matches_manual_twap_cost():
    # N=10, X=1000, trades of 100: permanent 1e-7*100*(0+100+...+900)=0.045,
    # temporary 1e-6*10*100^2=0.1 -> total 0.145.
    cost = ac_expected_cost(1000, 10, lam=0.0, sigma=0.3, eta=1e-6, gamma=1e-7)
    assert cost == pytest.approx(0.145)


def test_expected_cost_rises_with_risk_aversion():
    base = ac_expected_cost(10_000, 20, 0.0, 0.3, 1e-6, 1e-7)
    urgent = ac_expected_cost(10_000, 20, 1e-4, 0.3, 1e-6, 1e-7)
    assert urgent > base


def test_expected_cost_without_permanent_impact_is_temporary_only():
    # gamma=0 leaves only the temporary cost; adding permanent impact
    # on top can only raise the expected cost.
    temp_only = ac_expected_cost(10_000, 20, 1e-5, 0.3, 1e-6, 0.0)
    with_perm = ac_expected_cost(10_000, 20, 1e-5, 0.3, 1e-6, 1e-7)
    assert temp_only > 0
    assert with_perm > temp_only


def test_variance_falls_as_risk_aversion_rises():
    v0 = ac_variance(10_000, 20, 0.0, 0.3, 1e-6)
    v1 = ac_variance(10_000, 20, 1e-4, 0.3, 1e-6)
    assert v1 < v0
    assert v0 > 0


def test_variance_scales_with_sigma_squared():
    # lam=0 keeps the trajectory linear (independent of sigma), so
    # variance scales exactly with sigma^2.
    v1 = ac_variance(10_000, 20, 0.0, 0.3, 1e-6)
    v2 = ac_variance(10_000, 20, 0.0, 0.6, 1e-6)
    assert v2 == pytest.approx(4 * v1)


def test_efficient_frontier_cost_up_std_down():
    pts = efficient_frontier(10_000, 20, 0.3, 1e-6, 1e-7, [0.0, 1e-7, 1e-6, 1e-5, 1e-4])
    assert len(pts) == 5
    costs = [p["expected_cost"] for p in pts]
    stds = [p["std"] for p in pts]
    assert costs == sorted(costs)
    assert stds == sorted(stds, reverse=True)

import numpy as np
import pytest

from execution import ImpactParams
from execution.comparison import compare_many_orders, compare_strategies, frontier_table
from execution.simulation import (
    gbm_price_path,
    simulate_execution,
    synthetic_volume_profile,
)
from execution.strategies import twap_schedule


def test_gbm_path_length_and_start():
    p = gbm_price_path(100.0, 39, seed=1)
    assert len(p) == 40
    assert p[0] == pytest.approx(100.0)
    assert np.all(p > 0)


def test_gbm_path_is_deterministic_for_a_seed():
    a = gbm_price_path(100.0, 39, seed=7)
    b = gbm_price_path(100.0, 39, seed=7)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, gbm_price_path(100.0, 39, seed=8))


def test_gbm_path_flat_when_sigma_zero():
    p = gbm_price_path(100.0, 10, sigma=0.0, seed=3)
    assert np.all(p == pytest.approx(100.0))


def test_gbm_path_rejects_bad_inputs():
    with pytest.raises(ValueError):
        gbm_price_path(0.0, 10)
    with pytest.raises(ValueError):
        gbm_price_path(100.0, 0)


def test_volume_profile_is_positive_and_u_shaped():
    v = synthetic_volume_profile(39, seed=1)
    assert len(v) == 39
    assert np.all(v > 0)
    assert v[0] > v[19] and v[-1] > v[19]


def test_simulation_zero_impact_flat_prices_has_zero_shortfall():
    mids = np.full(40, 100.0)
    vols = np.full(39, 100_000.0)
    res = simulate_execution("TWAP", twap_schedule(10_000, 39), mids, vols,
                             ImpactParams(gamma=0.0, eta=0.0))
    assert res.shortfall == pytest.approx(0.0, abs=1e-6)
    assert res.avg_price == pytest.approx(100.0)
    assert res.total_cost == pytest.approx(1_000_000.0)


def test_simulation_positive_impact_raises_execution_price():
    mids = np.full(40, 100.0)
    vols = np.full(39, 100_000.0)
    res = simulate_execution("TWAP", twap_schedule(10_000, 39), mids, vols,
                             ImpactParams(gamma=1e-7, eta=2e-6))
    assert res.shortfall > 0
    assert res.avg_price > 100.0
    assert np.all(res.exec_prices >= 100.0)


def test_simulation_sqrt_impact_costs_differ_from_linear():
    mids = np.full(40, 100.0)
    vols = np.full(39, 100_000.0)
    params = ImpactParams(gamma=1e-7, eta=2e-6, sigma=0.003, adv=3_900_000)
    lin = simulate_execution("TWAP", twap_schedule(100_000, 39), mids, vols, params)
    sq = simulate_execution("TWAP", twap_schedule(100_000, 39), mids, vols, params, use_sqrt=True)
    assert lin.shortfall != pytest.approx(sq.shortfall)


def test_simulation_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        simulate_execution("TWAP", twap_schedule(1000, 10), np.full(10, 100.0),
                           np.full(10, 1000.0), ImpactParams())
    with pytest.raises(ValueError):
        simulate_execution("TWAP", np.array([100.0] * 9 + [-1.0]), np.full(11, 100.0),
                           np.full(10, 1000.0), ImpactParams())


def test_compare_strategies_sorted_cheapest_first():
    mids = gbm_price_path(100.0, 39, seed=42)
    vols = synthetic_volume_profile(39, seed=42)
    params = ImpactParams(gamma=1e-7, eta=2e-6, sigma=0.003, adv=float(vols.sum()))
    results = compare_strategies(100_000, mids, vols, params, 0.003, 2e-6)
    assert len(results) == 5
    assert {r.strategy for r in results} == {"TWAP", "VWAP", "POV-10%", "AC-lam=1e-6", "AC-lam=1e-4"}
    shorts = [r.shortfall for r in results]
    assert shorts == sorted(shorts)
    assert all(r.total_shares == pytest.approx(100_000) for r in results)


def test_compare_many_orders_returns_bps_per_strategy():
    mids = gbm_price_path(100.0, 39, seed=5)
    vols = synthetic_volume_profile(39, seed=5)
    params = ImpactParams(gamma=1e-7, eta=2e-6, sigma=0.003, adv=float(vols.sum()))
    out = compare_many_orders([10_000, 100_000], mids, vols, params, 0.003, 2e-6)
    assert set(out) == {"TWAP", "VWAP", "POV-10%", "AC-lam=1e-6", "AC-lam=1e-4"}
    assert all(len(v) == 2 for v in out.values())
    # Bigger orders cost more per share in bps under linear impact.
    assert out["TWAP"][1] > out["TWAP"][0]


def test_frontier_table_matches_frontier():
    table = frontier_table(10_000, 20, 0.3, 1e-6, 1e-7, [0.0, 1e-6, 1e-4])
    assert len(table) == 3
    assert table[0]["lam"] == 0.0
    assert table[2]["std"] < table[0]["std"]

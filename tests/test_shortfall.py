import numpy as np
import pytest

from execution.shortfall import (
    arrival_cost,
    average_execution_price,
    implementation_shortfall,
    market_vwap,
    vwap_slippage,
)


def test_arrival_cost():
    assert arrival_cost(1000, 100.0) == pytest.approx(100_000.0)


def test_arrival_cost_rejects_bad_inputs():
    with pytest.raises(ValueError):
        arrival_cost(0, 100.0)
    with pytest.raises(ValueError):
        arrival_cost(1000, -1.0)


def test_average_execution_price_is_volume_weighted():
    avg = average_execution_price(np.array([100.0, 102.0]), np.array([300.0, 100.0]))
    assert avg == pytest.approx(100.5)


def test_average_execution_price_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        average_execution_price(np.array([100.0]), np.array([100.0, 100.0]))


def test_shortfall_zero_when_executed_at_arrival():
    s = implementation_shortfall(np.array([100.0, 100.0]), np.array([500.0, 500.0]), 100.0)
    assert s == pytest.approx(0.0)


def test_shortfall_positive_when_buy_pays_above_arrival():
    # 1000 shares at 101 vs arrival 100 -> $1000 shortfall.
    s = implementation_shortfall(np.array([101.0]), np.array([1000.0]), 100.0)
    assert s == pytest.approx(1000.0)


def test_shortfall_bps_conversion():
    # $1000 on $100,000 arrival cost = 100 bps.
    s = implementation_shortfall(np.array([101.0]), np.array([1000.0]), 100.0, in_bps=True)
    assert s == pytest.approx(100.0)


def test_shortfall_rejects_shape_mismatch_and_empty():
    with pytest.raises(ValueError):
        implementation_shortfall(np.array([100.0, 101.0]), np.array([500.0]), 100.0)
    with pytest.raises(ValueError):
        implementation_shortfall(np.array([100.0]), np.array([0.0]), 100.0)


def test_market_vwap_is_volume_weighted():
    v = market_vwap(np.array([100.0, 102.0]), np.array([300.0, 100.0]))
    assert v == pytest.approx(100.5)


def test_vwap_slippage_zero_at_vwap():
    slip = vwap_slippage(
        np.array([100.5]), np.array([1000.0]),
        np.array([100.0, 102.0]), np.array([300.0, 100.0]),
    )
    assert slip == pytest.approx(0.0)


def test_vwap_slippage_sign_and_bps():
    slip = vwap_slippage(
        np.array([101.5]), np.array([1000.0]),
        np.array([100.0, 102.0]), np.array([300.0, 100.0]),
    )
    assert slip == pytest.approx(1.0)
    slip_bps = vwap_slippage(
        np.array([101.5]), np.array([1000.0]),
        np.array([100.0, 102.0]), np.array([300.0, 100.0]), in_bps=True,
    )
    assert slip_bps == pytest.approx(1.0 / 100.5 * 10_000)

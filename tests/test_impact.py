import numpy as np
import pytest

from execution.impact import (
    ImpactParams,
    execution_price,
    permanent_impact,
    sqrt_impact,
    temporary_impact,
)


def test_permanent_impact_is_linear_in_shares():
    assert permanent_impact(1000, 1e-7) == pytest.approx(1e-4)
    assert permanent_impact(2000, 1e-7) == pytest.approx(2e-4)


def test_permanent_impact_zero_shares_is_zero():
    assert permanent_impact(0, 1e-7) == 0.0


def test_permanent_impact_rejects_negative_inputs():
    with pytest.raises(ValueError):
        permanent_impact(-1, 1e-7)
    with pytest.raises(ValueError):
        permanent_impact(100, -1e-7)


def test_temporary_impact_is_linear_in_rate():
    assert temporary_impact(500, 2e-6) == pytest.approx(1e-3)
    assert temporary_impact(1000, 2e-6) == pytest.approx(2e-3)
    assert temporary_impact(0, 2e-6) == 0.0


def test_temporary_impact_rejects_negative_inputs():
    with pytest.raises(ValueError):
        temporary_impact(-5, 1e-6)
    with pytest.raises(ValueError):
        temporary_impact(5, -1e-6)


def test_sqrt_impact_zero_rate_is_zero():
    assert sqrt_impact(0, sigma=0.3, adv=1_000_000) == 0.0


def test_sqrt_impact_scales_with_square_root_of_rate():
    base = sqrt_impact(100, sigma=0.3, adv=1_000_000)
    assert sqrt_impact(400, sigma=0.3, adv=1_000_000) == pytest.approx(2 * base)
    assert sqrt_impact(10_000, sigma=0.3, adv=1_000_000) == pytest.approx(10 * base)


def test_sqrt_impact_is_concave_versus_linear():
    # 4x the rate: sqrt law doubles impact, linear law quadruples it.
    assert sqrt_impact(400, 0.3, 1_000_000) / sqrt_impact(100, 0.3, 1_000_000) == pytest.approx(2.0)
    assert temporary_impact(400, 1e-6) / temporary_impact(100, 1e-6) == pytest.approx(4.0)


def test_sqrt_impact_rejects_bad_inputs():
    with pytest.raises(ValueError):
        sqrt_impact(-1, 0.3, 1_000_000)
    with pytest.raises(ValueError):
        sqrt_impact(100, 0.3, 0)


def test_impact_params_rejects_bad_values():
    with pytest.raises(ValueError):
        ImpactParams(gamma=-1e-7)
    with pytest.raises(ValueError):
        ImpactParams(eta=-1e-6)
    with pytest.raises(ValueError):
        ImpactParams(adv=0)


def test_execution_price_no_impact_equals_mid():
    p = ImpactParams(gamma=0.0, eta=0.0)
    assert execution_price(100.0, 0.0, 500.0, p) == pytest.approx(100.0)


def test_execution_price_adds_permanent_and_temporary():
    p = ImpactParams(gamma=1e-7, eta=1e-6)
    # mid 100 + permanent 1e-7*10_000=0.001 + temporary 1e-6*500=0.0005
    assert execution_price(100.0, 10_000.0, 500.0, p) == pytest.approx(100.0015)


def test_execution_price_sqrt_variant():
    p = ImpactParams(gamma=0.0, eta=1e-6, sigma=0.3, adv=1_000_000)
    expected = 100.0 + sqrt_impact(10_000, 0.3, 1_000_000)
    assert execution_price(100.0, 0.0, 10_000.0, p, use_sqrt=True) == pytest.approx(expected)

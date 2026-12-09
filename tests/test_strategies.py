import numpy as np
import pytest

from execution.strategies import (
    ac_schedule,
    pov_schedule,
    twap_schedule,
    vwap_schedule,
)


def test_twap_is_equal_and_sums_to_total():
    s = twap_schedule(1000, 10)
    assert len(s) == 10
    assert s.sum() == pytest.approx(1000)
    assert np.all(s == 100)


def test_twap_rejects_bad_inputs():
    with pytest.raises(ValueError):
        twap_schedule(0, 10)
    with pytest.raises(ValueError):
        twap_schedule(1000, 0)


def test_vwap_is_proportional_to_profile_and_sums_to_total():
    s = vwap_schedule(1000, np.array([1.0, 2.0, 1.0]))
    assert s.sum() == pytest.approx(1000)
    assert s == pytest.approx([250, 500, 250])


def test_vwap_zero_volume_steps_get_zero_shares():
    s = vwap_schedule(1000, np.array([0.0, 1.0, 0.0, 3.0]))
    assert s == pytest.approx([0, 250, 0, 750])


def test_vwap_rejects_bad_profile():
    with pytest.raises(ValueError):
        vwap_schedule(1000, np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        vwap_schedule(1000, np.array([1.0, -1.0]))
    with pytest.raises(ValueError):
        vwap_schedule(1000, np.array([]))


def test_pov_trades_fixed_share_of_volume_until_done():
    s = pov_schedule(500, np.array([1000.0] * 10), 0.10)
    assert s.sum() == pytest.approx(500)
    assert s[:5] == pytest.approx([100] * 5)
    assert s[5:] == pytest.approx([0] * 5)


def test_pov_dumps_remainder_in_final_step():
    # 10% of 1000 = 100/step; 950 shares need 10 steps, last step takes 50.
    s = pov_schedule(950, np.array([1000.0] * 10), 0.10)
    assert s.sum() == pytest.approx(950)
    assert s[-1] == pytest.approx(50)
    assert np.all(s[:-1] == 100)


def test_pov_never_exceeds_participation_except_last_step():
    vols = np.array([500.0, 2000.0, 1000.0, 300.0])
    s = pov_schedule(1000, vols, 0.20)
    assert np.all(s[:-1] <= 0.20 * vols[:-1] + 1e-9)
    assert s.sum() == pytest.approx(1000)


def test_pov_rejects_bad_participation():
    with pytest.raises(ValueError):
        pov_schedule(1000, np.array([1000.0] * 5), 0.0)
    with pytest.raises(ValueError):
        pov_schedule(1000, np.array([1000.0] * 5), 1.5)


def test_ac_schedule_sums_to_total():
    s = ac_schedule(10_000, 20, lam=1e-5, sigma=0.3, eta=1e-6)
    assert len(s) == 20
    assert s.sum() == pytest.approx(10_000)
    assert np.all(s > 0)


def test_ac_schedule_lam_zero_equals_twap():
    ac = ac_schedule(1000, 10, lam=0.0, sigma=0.3, eta=1e-6)
    twap = twap_schedule(1000, 10)
    assert ac == pytest.approx(twap)


def test_ac_schedule_front_loads_with_risk_aversion():
    calm = ac_schedule(10_000, 10, lam=1e-7, sigma=0.3, eta=1e-6)
    urgent = ac_schedule(10_000, 10, lam=1e-3, sigma=0.3, eta=1e-6)
    assert urgent[0] > calm[0]
    assert urgent[-1] < calm[-1]

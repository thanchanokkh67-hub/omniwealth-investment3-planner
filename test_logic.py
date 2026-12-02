import pandas as pd
import pytest
import portfolio_core as pc


def test_reference_loads():
    ref = pc.load_reference()
    assert len(ref) >= 10 and ref["ticker"].is_unique


def test_profiles_sum_to_one():
    for name, t in pc.PROFILES.items():
        assert sum(t.values()) == pytest.approx(1.0), name


def test_risk_profile_bounds():
    assert pc.risk_profile([1] * 5) == "Conservative"
    assert pc.risk_profile([4] * 5) == "Aggressive"
    with pytest.raises(ValueError):
        pc.risk_profile([0, 1, 2, 3, 4])


def _holdings():
    return pd.DataFrame({"ticker": ["VOO", "BND"], "units": [10, 20],
                         "asset_class": ["Equity", "Bond"], "currency": ["USD", "USD"]})


def test_portfolio_value_and_weights():
    t = pc.portfolio_table(_holdings(), {"VOO": 500, "BND": 75}, usdthb=35)
    assert t["value_thb"].sum() == pytest.approx((5000 + 1500) * 35)
    assert t["weight"].sum() == pytest.approx(1.0)


def test_missing_price_raises():
    with pytest.raises(ValueError):
        pc.portfolio_table(_holdings(), {"VOO": 500}, 35)


def test_rebalance_trades_net_zero():
    t = pc.portfolio_table(_holdings(), {"VOO": 500, "BND": 75}, 35)
    plan = pc.rebalance_plan(t, "Balanced", cash_thb=10000)
    assert plan["trade_thb"].sum() == pytest.approx(0, abs=1e-6)


def test_expected_stats_and_monte_carlo():
    ref = pc.load_reference()
    w = pd.Series({"VOO": 0.6, "BND": 0.4})
    mu, sig = pc.expected_stats(w, ref)
    assert 0.04 < mu < 0.085 and 0 < sig < 0.16
    mc = pc.monte_carlo(100000, 5000, 10, mu, sig, n=500)
    assert (mc["p10"] <= mc["p50"]).all() and (mc["p50"] <= mc["p90"]).all()
    assert len(mc) == 11

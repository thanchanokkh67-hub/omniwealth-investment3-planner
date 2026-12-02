"""ทดสอบตรรกะใน portfolio_core.py — รันด้วย `pytest -q` หรือ `python test_logic.py`"""
import numpy as np
import portfolio_core as pc

A = pc.load_assets()


def test_assets_loaded():
    assert len(A) >= 15
    assert A["asset_id"].is_unique
    assert A["liquidity"].between(1, 5).all()
    assert (A["volatility"] > 0).all()


def test_sample_portfolios_valid():
    for name, w in pc.SAMPLE_PORTFOLIOS.items():
        assert pc.validate_weights(w, A) == [], name
        assert abs(sum(w.values()) - 100) < 1e-9


def test_risk_ordering():
    s = {k: pc.portfolio_stats(w, A) for k, w in pc.SAMPLE_PORTFOLIOS.items()}
    assert s["low"]["volatility"] < s["medium"]["volatility"] < s["high"]["volatility"]
    assert s["low"]["exp_return"] < s["medium"]["exp_return"] < s["high"]["exp_return"]


def test_diversification_reduces_risk():
    w = pc.SAMPLE_PORTFOLIOS["medium"]
    st = pc.portfolio_stats(w, A)
    naive = sum(w[k] / 100 * A.loc[k, "volatility"] for k in w)
    assert 0 < st["volatility"] < naive


def test_weights_must_sum_100():
    assert any("100%" in e for e in pc.validate_weights({"EQ_TH": 50}, A))


def test_group_cap_no_double_count():
    # ทองสามรูปแบบรวมกันเกิน 20% ต้องถูกจับ แม้แต่ละตัวไม่เกิน
    w = {"BOND_GOV": 60, "GOLD_BAR": 14, "GOLD_ORN": 13, "GOLD_FUND": 13}
    assert any("gold" in e for e in pc.validate_weights(w, A))
    assert pc.group_weights(w, A)["gold"] == 40


def test_crypto_cap():
    w = {"BOND_GOV": 70, "CRYPTO_BTC": 15, "CRYPTO_ETH": 15}
    assert any("crypto" in e for e in pc.validate_weights(w, A))


def test_unknown_and_negative():
    assert pc.validate_weights({"XXX": 100}, A)
    assert any("ติดลบ" in e for e in pc.validate_weights({"EQ_TH": 110, "BOND_GOV": -10}, A))


def test_classify_risk():
    n = len(pc.QUESTIONNAIRE)
    assert pc.classify_risk(pc.risk_score([0] * n)) == "low"
    assert pc.classify_risk(pc.risk_score([3] * n)) == "high"
    assert pc.classify_risk(pc.risk_score([1, 2, 1, 2, 1, 2])) == "medium"


def test_risk_score_validation():
    for bad in ([0], [0, 0, 0, 0, 0, 4]):
        try:
            pc.risk_score(bad)
        except ValueError:
            continue
        raise AssertionError("ควร raise ValueError")


def test_monte_carlo():
    t, final = pc.monte_carlo(6, 10, 100_000, 5_000, 10)
    assert len(t) == 11 and len(final) == 2000
    assert (t["p10"] <= t["p50"]).all() and (t["p50"] <= t["p90"]).all()
    assert t.loc[0, "p50"] == 100_000
    t2, _ = pc.monte_carlo(6, 10, 100_000, 5_000, 10)
    assert np.allclose(t["p50"], t2["p50"])  # seed คงที่
    z, _ = pc.monte_carlo(0.0001, 0.0001, 1000, 0, 5)
    assert abs(z.loc[5, "p50"] - 1000) < 1


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print("PASS", f.__name__)
    print(f"{len(fns)} tests passed")

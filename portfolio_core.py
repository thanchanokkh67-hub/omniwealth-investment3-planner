"""OmniWealth - core logic (ไม่ผูกกับ Streamlit เพื่อให้ทดสอบได้)
ข้อมูลผลตอบแทน/ความผันผวนใน funds_reference.csv เป็นสมมติฐานเพื่อการศึกษา ไม่ใช่คำแนะนำการลงทุน
"""
from pathlib import Path
import numpy as np
import pandas as pd

REF_PATH = Path(__file__).parent / "funds_reference.csv"

# เป้าหมายสัดส่วนสินทรัพย์ตามระดับความเสี่ยง (รวม = 1.0)
PROFILES = {
    "Conservative": {"Equity": 0.20, "Bond": 0.60, "REIT": 0.05, "Gold": 0.10, "Crypto": 0.00, "Cash": 0.05},
    "Moderate":     {"Equity": 0.45, "Bond": 0.30, "REIT": 0.10, "Gold": 0.10, "Crypto": 0.02, "Cash": 0.03},
    "Balanced":     {"Equity": 0.55, "Bond": 0.20, "REIT": 0.10, "Gold": 0.10, "Crypto": 0.03, "Cash": 0.02},
    "Aggressive":   {"Equity": 0.70, "Bond": 0.05, "REIT": 0.10, "Gold": 0.07, "Crypto": 0.07, "Cash": 0.01},
}

# คำถามประเมินความเสี่ยง: แต่ละข้อตอบ 1-4 คะแนน
QUESTIONS = [
    "ระยะเวลาลงทุนที่ตั้งใจ (1 = <1 ปี, 4 = >10 ปี)",
    "รับการขาดทุนชั่วคราวได้มากแค่ไหน (1 = ไม่ได้เลย, 4 = >30%)",
    "ประสบการณ์การลงทุน (1 = ไม่มี, 4 = มากกว่า 5 ปี)",
    "สัดส่วนเงินลงทุนต่อเงินออมรวม (1 = >70%, 4 = <10%)",
    "ถ้าพอร์ตตก 20% คุณจะ (1 = ขายทั้งหมด, 4 = ซื้อเพิ่ม)",
]


def load_reference(path=REF_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"ticker", "name", "asset_class", "yahoo_symbol", "exp_return", "volatility"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"funds_reference.csv ขาดคอลัมน์: {missing}")
    return df


def risk_profile(scores) -> str:
    """รับคะแนนรายข้อ (1-4) -> ชื่อโปรไฟล์"""
    scores = list(scores)
    if not scores or any(s < 1 or s > 4 for s in scores):
        raise ValueError("คะแนนต้องอยู่ระหว่าง 1-4")
    pct = (sum(scores) - len(scores)) / (3 * len(scores))  # 0..1
    if pct < 0.25:
        return "Conservative"
    if pct < 0.50:
        return "Moderate"
    if pct < 0.75:
        return "Balanced"
    return "Aggressive"


def portfolio_table(holdings: pd.DataFrame, prices: dict, usdthb: float) -> pd.DataFrame:
    """holdings: ticker, units, asset_class, currency. prices: {ticker: ราคาล่าสุดในสกุลเงินของสินทรัพย์}.
    คืนตารางพร้อมมูลค่า THB และน้ำหนัก"""
    df = holdings.copy()
    df["price"] = df["ticker"].map(prices)
    if df["price"].isna().any():
        raise ValueError("ไม่มีราคาของ: " + ", ".join(df.loc[df["price"].isna(), "ticker"]))
    fx = np.where(df["currency"] == "USD", usdthb, 1.0)
    df["value_thb"] = df["units"] * df["price"] * fx
    total = df["value_thb"].sum()
    df["weight"] = df["value_thb"] / total if total > 0 else 0.0
    return df


def allocation_by_class(table: pd.DataFrame) -> pd.Series:
    return table.groupby("asset_class")["weight"].sum().sort_values(ascending=False)


def rebalance_plan(table: pd.DataFrame, profile: str, cash_thb: float = 0.0) -> pd.DataFrame:
    """เทียบสัดส่วนปัจจุบันกับเป้าหมาย -> จำนวนเงิน (THB) ที่ควรซื้อ(+)/ขาย(-) ต่อ asset class"""
    target = PROFILES[profile]
    total = table["value_thb"].sum() + cash_thb
    current = table.groupby("asset_class")["value_thb"].sum()
    current["Cash"] = current.get("Cash", 0.0) + cash_thb
    rows = []
    for cls, w in target.items():
        cur = float(current.get(cls, 0.0))
        tgt = w * total
        rows.append({"asset_class": cls, "current_thb": cur, "target_thb": tgt,
                     "current_w": cur / total if total else 0, "target_w": w, "trade_thb": tgt - cur})
    return pd.DataFrame(rows)


def expected_stats(weights: pd.Series, ref: pd.DataFrame, rho: float = 0.5):
    """ผลตอบแทนคาดหวังและความผันผวนของพอร์ต (สมมติสหสัมพันธ์เท่ากันทุกคู่ = rho)"""
    r = ref.set_index("ticker").loc[weights.index]
    w = weights.values / weights.values.sum()
    mu = float((w * r["exp_return"].values).sum())
    s = r["volatility"].values
    cov = rho * np.outer(s, s)
    np.fill_diagonal(cov, s ** 2)
    return mu, float(np.sqrt(w @ cov @ w))


def monte_carlo(initial, monthly, years, mu, sigma, n=2000, seed=42) -> pd.DataFrame:
    """จำลองมูลค่าพอร์ตรายปี คืนเปอร์เซ็นไทล์ 10/50/90"""
    rng = np.random.default_rng(seed)
    m_mu, m_sig = mu / 12, sigma / np.sqrt(12)
    vals = np.full(n, float(initial))
    out = [{"year": 0, "p10": initial, "p50": initial, "p90": initial}]
    for y in range(1, years + 1):
        for _ in range(12):
            vals = (vals + monthly) * (1 + rng.normal(m_mu, m_sig, n))
        p10, p50, p90 = np.percentile(vals, [10, 50, 90])
        out.append({"year": y, "p10": p10, "p50": p50, "p90": p90})
    return pd.DataFrame(out)

"""portfolio_core.py — ตรรกะหลักของ Investment Planner (ไม่ผูกกับ Streamlit)

โครงงาน: การวางแผนการลงทุนในสินทรัพย์ทางการเงินและสินทรัพย์ทางเลือก
ทีม: อ้วนกลมอารมณ์ดี

หมายเหตุ: ตัวเลขผลตอบแทน/ความผันผวนใน assets_reference.csv เป็น "สมมติฐานเพื่อการเรียนรู้"
ไม่ใช่ข้อมูลจริง ควรแทนที่ด้วยข้อมูลจาก SET / ก.ล.ต. / ThaiBMA ก่อนนำเสนอ
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).with_name("assets_reference.csv")
RISK_FREE_PCT = 2.0
TOL = 0.01

REQUIRED_COLS = [
    "asset_id", "name_th", "name_en", "group", "category", "dedupe_group",
    "corr_class", "exp_return", "volatility", "liquidity", "min_horizon_years",
    "min_invest_thb", "max_weight_pct", "pros", "cons", "source_hint",
]

RISK_LABELS = {"low": "ความเสี่ยงต่ำ", "medium": "ความเสี่ยงปานกลาง", "high": "ความเสี่ยงสูง"}

# พอร์ตตัวอย่าง 3 แบบ (น้ำหนัก % รวม 100) — แต่ละสินทรัพย์นับครั้งเดียว
SAMPLE_PORTFOLIOS: dict[str, dict[str, float]] = {
    "low": {"BOND_GOV": 25, "BOND_CORP": 15, "FUND_BOND": 28, "FUND_MIX": 10,
            "EQ_TH": 8, "EQ_GL": 4, "GOLD_BAR": 10},
    "medium": {"BOND_GOV": 10, "BOND_CORP": 10, "FUND_BOND": 10, "FUND_MIX": 10,
               "EQ_TH": 17, "EQ_GL": 15, "FUND_EQ": 5, "RE": 5, "GOLD_BAR": 10,
               "CRYPTO_BTC": 4, "CRYPTO_ETH": 2, "WATCH": 2},
    "high": {"EQ_TH": 20, "EQ_GL": 25, "FUND_EQ": 10, "RE": 10, "CRYPTO_BTC": 8,
             "CRYPTO_ETH": 5, "GOLD_BAR": 7, "OIL": 3, "DERIV": 3, "BOND_CORP": 4,
             "AMULET": 2, "WATCH": 3},
}

QUESTIONNAIRE = [
    {"q": "ระยะเวลาที่คุณตั้งใจลงทุน",
     "options": ["ไม่เกิน 1 ปี", "1–3 ปี", "3–7 ปี", "มากกว่า 7 ปี"]},
    {"q": "เป้าหมายหลักของการลงทุน",
     "options": ["รักษาเงินต้น", "ได้ผลตอบแทนสม่ำเสมอ", "เติบโตระยะยาว", "ผลตอบแทนสูงสุดแม้เสี่ยงมาก"]},
    {"q": "หากพอร์ตลดลง 20% ในเดือนเดียว คุณจะ...",
     "options": ["ขายทั้งหมดทันที", "ขายบางส่วน", "ถือต่อ", "ซื้อเพิ่ม"]},
    {"q": "ประสบการณ์การลงทุนของคุณ",
     "options": ["ไม่เคยลงทุน", "เคยฝากเงิน/ซื้อกองทุนตราสารหนี้", "เคยลงทุนหุ้น/กองทุนหุ้น", "เคยลงทุนสินทรัพย์ความเสี่ยงสูง (คริปโต/อนุพันธ์)"]},
    {"q": "เงินลงทุนนี้คิดเป็นสัดส่วนเท่าใดของเงินออมทั้งหมด",
     "options": ["มากกว่า 75%", "50–75%", "25–50%", "น้อยกว่า 25%"]},
    {"q": "ความมั่นคงของรายได้",
     "options": ["ไม่แน่นอนมาก", "ค่อนข้างไม่แน่นอน", "ค่อนข้างมั่นคง", "มั่นคงมาก"]},
]


# ---------------------------------------------------------------- data
def load_assets(path: Path | str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"ขาดคอลัมน์: {missing}")
    if df["asset_id"].duplicated().any():
        raise ValueError("asset_id ซ้ำกัน")
    return df.set_index("asset_id", drop=False)


# ---------------------------------------------------------------- risk profile
def risk_score(answers: list[int]) -> int:
    """answers = ดัชนีตัวเลือก 0-3 ของแต่ละข้อ → คะแนนรวม (ข้อละ 1-4)"""
    if len(answers) != len(QUESTIONNAIRE):
        raise ValueError("จำนวนคำตอบไม่ครบ")
    if any(a not in (0, 1, 2, 3) for a in answers):
        raise ValueError("คำตอบต้องเป็น 0-3")
    return sum(a + 1 for a in answers)


def classify_risk(score: int, n_questions: int = len(QUESTIONNAIRE)) -> str:
    lo, hi = n_questions, 4 * n_questions
    pct = (score - lo) / (hi - lo)
    if pct < 0.34:
        return "low"
    if pct < 0.67:
        return "medium"
    return "high"


# ---------------------------------------------------------------- allocation
def sample_weights(profile: str) -> dict[str, float]:
    return dict(SAMPLE_PORTFOLIOS[profile])


def group_weights(weights: dict[str, float], assets: pd.DataFrame) -> pd.Series:
    """รวมน้ำหนักตาม dedupe_group เพื่อไม่ให้นับสินทรัพย์ชนิดเดียวกันซ้ำ"""
    s = pd.Series(weights, dtype=float)
    return s.groupby(assets.loc[s.index, "dedupe_group"]).sum()


def validate_weights(weights: dict[str, float], assets: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    unknown = [k for k in weights if k not in assets.index]
    if unknown:
        return [f"ไม่รู้จักสินทรัพย์: {unknown}"]
    if any(v < 0 for v in weights.values()):
        errors.append("น้ำหนักต้องไม่ติดลบ")
    total = sum(weights.values())
    if abs(total - 100) > TOL:
        errors.append(f"น้ำหนักรวมต้องเท่ากับ 100% (ตอนนี้ {total:.2f}%)")
    gw = group_weights(weights, assets)
    caps = assets.groupby("dedupe_group")["max_weight_pct"].min()
    for g, w in gw.items():
        if w > caps[g] + TOL:
            errors.append(f"กลุ่ม '{g}' รวม {w:.1f}% เกินเพดาน {caps[g]:.0f}%")
    return errors


# ---------------------------------------------------------------- statistics
_RHO = {
    frozenset(["bond", "equity"]): 0.1, frozenset(["bond", "mixed"]): 0.4,
    frozenset(["equity", "mixed"]): 0.8, frozenset(["equity", "crypto"]): 0.3,
    frozenset(["equity", "realasset"]): 0.4, frozenset(["equity", "commodity"]): 0.15,
    frozenset(["equity", "deriv"]): 0.5, frozenset(["bond", "realasset"]): 0.2,
}


def pair_rho(a: pd.Series, b: pd.Series) -> float:
    if a.name == b.name:
        return 1.0
    if a["dedupe_group"] == b["dedupe_group"]:
        return 0.95
    ca, cb = a["corr_class"], b["corr_class"]
    if ca == cb:
        return 0.3 if ca in ("deriv", "collectible") else 0.6
    return _RHO.get(frozenset([ca, cb]), 0.15)


def corr_matrix(ids: list[str], assets: pd.DataFrame) -> np.ndarray:
    n = len(ids)
    m = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = pair_rho(assets.loc[ids[i]], assets.loc[ids[j]])
    return m


def portfolio_stats(weights: dict[str, float], assets: pd.DataFrame,
                    rf_pct: float = RISK_FREE_PCT) -> dict[str, float]:
    ids = [k for k, v in weights.items() if v > 0]
    w = np.array([weights[k] for k in ids]) / 100.0
    sub = assets.loc[ids]
    mu = float(w @ sub["exp_return"].to_numpy())
    sig = sub["volatility"].to_numpy()
    cov = np.outer(sig, sig) * corr_matrix(ids, assets)
    vol = float(np.sqrt(max(w @ cov @ w, 0.0)))
    return {
        "exp_return": mu,
        "volatility": vol,
        "sharpe": (mu - rf_pct) / vol if vol > 0 else float("nan"),
        "liquidity": float(w @ sub["liquidity"].to_numpy()),
        "min_horizon_years": float(w @ sub["min_horizon_years"].to_numpy()),
    }


def compare_portfolios(portfolios: dict[str, dict[str, float]],
                       assets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, w in portfolios.items():
        s = portfolio_stats(w, assets)
        rows.append({"พอร์ต": RISK_LABELS.get(name, name),
                     "ผลตอบแทนคาดหวัง (%/ปี)": round(s["exp_return"], 2),
                     "ความผันผวน (%)": round(s["volatility"], 2),
                     "Sharpe": round(s["sharpe"], 2),
                     "สภาพคล่องเฉลี่ย (1-5)": round(s["liquidity"], 2),
                     "ระยะลงทุนเฉลี่ย (ปี)": round(s["min_horizon_years"], 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- simulation
def monte_carlo(mu_pct: float, sigma_pct: float, initial: float, monthly: float,
                years: int, n_sims: int = 2000, seed: int = 42):
    """จำลองมูลค่าพอร์ตรายปี (lognormal) → (ตารางเปอร์เซ็นไทล์, มูลค่าสุดท้ายทุกเส้นทาง)"""
    rng = np.random.default_rng(seed)
    mu, sigma = mu_pct / 100, sigma_pct / 100
    var_log = np.log(1 + (sigma / (1 + mu)) ** 2)
    log_mean = np.log(1 + mu) - 0.5 * var_log
    gross = np.exp(log_mean + np.sqrt(var_log) * rng.standard_normal((n_sims, years)))
    annual = monthly * 12
    bal = np.full(n_sims, float(initial))
    path = [bal.copy()]
    for t in range(years):
        bal = (bal + annual / 2) * gross[:, t] + annual / 2
        path.append(bal.copy())
    path = np.array(path)
    table = pd.DataFrame({
        "year": np.arange(years + 1),
        "p10": np.percentile(path, 10, axis=1),
        "p50": np.percentile(path, 50, axis=1),
        "p90": np.percentile(path, 90, axis=1),
        "contributed": initial + annual * np.arange(years + 1),
    })
    return table, path[-1]

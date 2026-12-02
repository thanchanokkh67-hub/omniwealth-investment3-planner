"""OmniWealth Global Multi-Asset & Live Price Terminal  (Streamlit)"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import portfolio_core as pc

st.set_page_config(page_title="OmniWealth Terminal", page_icon="🌐", layout="wide")
st.title("🌐 OmniWealth: Global Multi-Asset & Live Price Terminal")
st.caption("เพื่อการศึกษา (INI373) ไม่ใช่คำแนะนำการลงทุน | ข้อมูลราคาจาก Yahoo Finance อาจล่าช้า")

ref = pc.load_reference()


@st.cache_data(ttl=300, show_spinner="กำลังดึงราคาล่าสุด...")
def fetch_prices(symbols: tuple) -> pd.DataFrame:
    import yfinance as yf
    rows = []
    for s in symbols:
        try:
            h = yf.Ticker(s).history(period="1mo")["Close"].dropna()
            rows.append({"yahoo_symbol": s, "price": float(h.iloc[-1]),
                         "chg_1d_%": float(h.pct_change().iloc[-1] * 100),
                         "chg_1m_%": float((h.iloc[-1] / h.iloc[0] - 1) * 100)})
        except Exception:
            rows.append({"yahoo_symbol": s, "price": np.nan, "chg_1d_%": np.nan, "chg_1m_%": np.nan})
    return pd.DataFrame(rows)


tab1, tab2, tab3, tab4 = st.tabs(["📈 Live Prices", "🧭 Risk Profile", "💼 Portfolio & Rebalance", "🔮 Projection"])

# ---------- Live Prices ----------
with tab1:
    classes = st.multiselect("กลุ่มสินทรัพย์", sorted(ref["asset_class"].unique()),
                             default=sorted(ref["asset_class"].unique()))
    sub = ref[ref["asset_class"].isin(classes)]
    prices = fetch_prices(tuple(sub["yahoo_symbol"]))
    view = sub.merge(prices, on="yahoo_symbol")[
        ["ticker", "name", "asset_class", "currency", "price", "chg_1d_%", "chg_1m_%"]]
    if view["price"].isna().all():
        st.warning("ดึงราคาไม่สำเร็จ (ออฟไลน์หรือถูกจำกัดการเข้าถึง) ลองใหม่ภายหลัง")
    st.dataframe(view.round(2), use_container_width=True, hide_index=True)
    pick = st.selectbox("ดูกราฟย้อนหลัง", sub["ticker"])
    per = st.radio("ช่วงเวลา", ["1mo", "6mo", "1y", "5y"], index=2, horizontal=True)
    try:
        import yfinance as yf
        sym = sub.set_index("ticker").loc[pick, "yahoo_symbol"]
        hist = yf.Ticker(sym).history(period=per)["Close"]
        st.plotly_chart(px.line(hist, labels={"value": "ราคา", "Date": ""}), use_container_width=True)
    except Exception:
        st.info("ไม่สามารถแสดงกราฟได้ในขณะนี้")

# ---------- Risk Profile ----------
with tab2:
    st.subheader("แบบประเมินความเสี่ยง")
    scores = [st.slider(q, 1, 4, 2, key=f"q{i}") for i, q in enumerate(pc.QUESTIONS)]
    prof = pc.risk_profile(scores)
    st.session_state["profile"] = prof
    st.success(f"โปรไฟล์ของคุณ: **{prof}**")
    tgt = pd.Series(pc.PROFILES[prof]).rename("weight").reset_index().rename(columns={"index": "asset_class"})
    st.plotly_chart(px.pie(tgt, names="asset_class", values="weight", hole=0.45,
                           title="สัดส่วนเป้าหมาย"), use_container_width=True)

# ---------- Portfolio ----------
with tab3:
    st.subheader("พอร์ตของฉัน")
    default = pd.DataFrame({"ticker": ["VOO", "VT", "BND", "GLD", "BTC"], "units": [10.0, 5.0, 30.0, 8.0, 0.05]})
    edited = st.data_editor(default, num_rows="dynamic", use_container_width=True,
                            column_config={"ticker": st.column_config.SelectboxColumn(
                                options=list(ref[ref["asset_class"] != "FX"]["ticker"]))})
    cash = st.number_input("เงินสด (THB)", min_value=0.0, value=50000.0, step=1000.0)
    edited = edited.dropna()
    if not edited.empty:
        h = edited.merge(ref[["ticker", "asset_class", "currency", "yahoo_symbol"]], on="ticker")
        pr = fetch_prices(tuple(h["yahoo_symbol"]) + ("THB=X",)).set_index("yahoo_symbol")["price"]
        usdthb = pr.get("THB=X", np.nan)
        if np.isnan(usdthb):
            usdthb = st.number_input("USD/THB (ดึงอัตโนมัติไม่ได้ กรอกเอง)", value=35.0)
        price_map = dict(zip(h["ticker"], h["yahoo_symbol"].map(pr)))
        try:
            table = pc.portfolio_table(h, price_map, usdthb)
            total = table["value_thb"].sum() + cash
            c1, c2 = st.columns(2)
            c1.metric("มูลค่ารวม (THB)", f"{total:,.0f}")
            c2.metric("USD/THB", f"{usdthb:.2f}")
            st.dataframe(table[["ticker", "units", "price", "value_thb", "weight"]].round(4),
                         use_container_width=True, hide_index=True)
            plan = pc.rebalance_plan(table, st.session_state.get("profile", "Balanced"), cash)
            st.markdown(f"**แผน Rebalance** ตามโปรไฟล์ `{st.session_state.get('profile', 'Balanced')}` (+ = ซื้อ, − = ขาย)")
            st.dataframe(plan.round(2), use_container_width=True, hide_index=True)
            st.session_state["weights"] = table.set_index("ticker")["weight"]
            st.session_state["total"] = total
        except ValueError as e:
            st.error(str(e))

# ---------- Projection ----------
with tab4:
    st.subheader("จำลองมูลค่าพอร์ต (Monte Carlo)")
    w = st.session_state.get("weights")
    if w is None:
        st.info("กรอกพอร์ตที่แท็บ Portfolio ก่อน")
    else:
        mu, sig = pc.expected_stats(w, ref)
        c1, c2 = st.columns(2)
        c1.metric("ผลตอบแทนคาดหวัง/ปี", f"{mu:.2%}")
        c2.metric("ความผันผวน/ปี", f"{sig:.2%}")
        monthly = st.number_input("ออมเพิ่มต่อเดือน (THB)", 0.0, value=5000.0, step=1000.0)
        years = st.slider("จำนวนปี", 1, 30, 10)
        mc = pc.monte_carlo(st.session_state["total"], monthly, years, mu, sig)
        st.plotly_chart(px.line(mc, x="year", y=["p10", "p50", "p90"],
                                labels={"value": "THB", "variable": "เปอร์เซ็นไทล์"}), use_container_width=True)
        st.caption("สมมติฐานผลตอบแทน/ความผันผวนอยู่ใน funds_reference.csv และสหสัมพันธ์ระหว่างสินทรัพย์ = 0.5")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import portfolio_core as pc

st.set_page_config(page_title="Investment Planner | อ้วนกลมอารมณ์ดี", page_icon="💰", layout="wide")


@st.cache_data
def get_assets() -> pd.DataFrame:
    return pc.load_assets()


assets = get_assets()
GROUP_TH = {"financial": "สินทรัพย์ทางการเงิน", "alternative": "สินทรัพย์ทางเลือก", "both": "ทั้งสองกลุ่ม"}

st.title("💰 การวางแผนการลงทุนในสินทรัพย์ทางการเงินและสินทรัพย์ทางเลือก")
st.caption("Investment Planning in Financial Assets and Alternative Investments • ทีม อ้วนกลมอารมณ์ดี")
st.warning("โครงงานเพื่อการเรียนรู้: เป็นการจำลองเท่านั้น ไม่มีการนำเงินจริงไปลงทุน "
           "และตัวเลขผลตอบแทน/ความเสี่ยงเป็นสมมติฐาน ไม่ใช่คำแนะนำการลงทุน", icon="⚠️")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📚 ข้อมูลสินทรัพย์", "🧭 ประเมินความเสี่ยง", "📊 จัดพอร์ต", "🔮 จำลองอนาคต", "ℹ️ เกี่ยวกับโครงงาน"])

# ------------------------------------------------------------------ 1) ข้อมูลสินทรัพย์
with tab1:
    st.subheader("เปรียบเทียบผลตอบแทน ความเสี่ยง และสภาพคล่อง")
    groups = st.multiselect("กลุ่มสินทรัพย์", list(GROUP_TH), default=list(GROUP_TH),
                            format_func=GROUP_TH.get)
    view = assets[assets["group"].isin(groups)]
    show = view[["name_th", "group", "exp_return", "volatility", "liquidity",
                 "min_horizon_years", "min_invest_thb", "max_weight_pct"]].rename(columns={
        "name_th": "สินทรัพย์", "group": "กลุ่ม", "exp_return": "ผลตอบแทนคาดหวัง (%/ปี)",
        "volatility": "ความผันผวน (%)", "liquidity": "สภาพคล่อง (1-5)",
        "min_horizon_years": "ระยะลงทุนขั้นต่ำ (ปี)", "min_invest_thb": "เงินลงทุนขั้นต่ำ (บาท)",
        "max_weight_pct": "เพดานน้ำหนัก (%)"})
    show["กลุ่ม"] = show["กลุ่ม"].map(GROUP_TH)
    st.dataframe(show, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    fig = px.scatter(view, x="volatility", y="exp_return", color="group", size="liquidity",
                     text="name_en", labels={"volatility": "ความผันผวน (%)", "exp_return": "ผลตอบแทนคาดหวัง (%)"},
                     title="Risk vs Return (ขนาดจุด = สภาพคล่อง)")
    fig.update_traces(textposition="top center")
    c1.plotly_chart(fig, use_container_width=True)
    c2.plotly_chart(px.bar(view.sort_values("liquidity"), x="liquidity", y="name_th", orientation="h",
                           title="สภาพคล่อง (5 = สูงสุด)", labels={"liquidity": "คะแนน", "name_th": ""}),
                    use_container_width=True)

    st.markdown("#### ข้อดี–ข้อจำกัด")
    for _, r in view.iterrows():
        with st.expander(r["name_th"]):
            st.markdown(f"**ข้อดี:** {r['pros']}  \n**ข้อจำกัด:** {r['cons']}  \n"
                        f"**แหล่งข้อมูลอ้างอิง:** {r['source_hint']}")

# ------------------------------------------------------------------ 2) ประเมินความเสี่ยง
with tab2:
    st.subheader("แบบประเมินระดับความเสี่ยงที่รับได้")
    with st.form("risk_form"):
        answers = []
        for i, q in enumerate(pc.QUESTIONNAIRE):
            choice = st.radio(f"{i + 1}. {q['q']}", q["options"], index=1, key=f"q{i}")
            answers.append(q["options"].index(choice))
        submitted = st.form_submit_button("ประเมินผล")
    if submitted:
        score = pc.risk_score(answers)
        st.session_state["profile"] = pc.classify_risk(score)
        st.session_state["score"] = score
    if "profile" in st.session_state:
        p = st.session_state["profile"]
        st.success(f"คะแนน {st.session_state['score']}/{4 * len(pc.QUESTIONNAIRE)} → "
                   f"นักลงทุน **{pc.RISK_LABELS[p]}**  (ไปแท็บ 'จัดพอร์ต' เพื่อดูพอร์ตแนะนำ)")

# ------------------------------------------------------------------ 3) จัดพอร์ต
with tab3:
    st.subheader("จัดสรรเงินลงทุน")
    options = ["low", "medium", "high", "custom"]
    default = st.session_state.get("profile", "medium")
    base = st.selectbox("เริ่มจาก", options, index=options.index(default),
                        format_func=lambda k: "กำหนดเอง (เริ่มจากศูนย์)" if k == "custom"
                        else f"พอร์ต{pc.RISK_LABELS[k]}")
    init = pc.sample_weights(base) if base != "custom" else {}
    table = pd.DataFrame({"asset_id": assets.index, "สินทรัพย์": assets["name_th"].values,
                          "น้ำหนัก (%)": [float(init.get(i, 0)) for i in assets.index]})
    edited = st.data_editor(table, hide_index=True, use_container_width=True, key=f"ed_{base}",
                            disabled=["asset_id", "สินทรัพย์"],
                            column_config={"น้ำหนัก (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=1.0)})
    weights = {a: float(w_) for a, w_ in zip(edited["asset_id"], edited["น้ำหนัก (%)"]) if w_ > 0}
    errors = pc.validate_weights(weights, assets) if weights else ["ยังไม่ได้ใส่น้ำหนัก"]
    for e in errors:
        st.error(e)
    if not errors:
        st.session_state["weights"] = weights
        s = pc.portfolio_stats(weights, assets)
        m = st.columns(4)
        m[0].metric("ผลตอบแทนคาดหวัง", f"{s['exp_return']:.2f}% / ปี")
        m[1].metric("ความผันผวน", f"{s['volatility']:.2f}%")
        m[2].metric("Sharpe", f"{s['sharpe']:.2f}")
        m[3].metric("สภาพคล่องเฉลี่ย", f"{s['liquidity']:.2f} / 5")
        gw = pc.group_weights(weights, assets).rename("w").reset_index()
        name_map = assets.drop_duplicates("dedupe_group").set_index("dedupe_group")["name_th"]
        gw["ชื่อ"] = gw["dedupe_group"].map(name_map)
        st.plotly_chart(px.pie(gw, names="ชื่อ", values="w", hole=0.4,
                               title="สัดส่วนพอร์ต (รวมสินทรัพย์ชนิดเดียวกัน ไม่นับซ้ำ)"),
                        use_container_width=True)
        out = pd.DataFrame({"asset_id": list(weights), "weight_pct": list(weights.values())})
        st.download_button("⬇️ ดาวน์โหลดพอร์ต (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                           "my_portfolio.csv", "text/csv")

    st.markdown("#### เปรียบเทียบพอร์ตตัวอย่าง 3 แบบ")
    cmp_df = pc.compare_portfolios(pc.SAMPLE_PORTFOLIOS, assets)
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ 4) จำลองอนาคต
with tab4:
    st.subheader("จำลองมูลค่าพอร์ตในอนาคต (Monte Carlo)")
    w = st.session_state.get("weights", pc.sample_weights("medium"))
    s = pc.portfolio_stats(w, assets)
    st.caption(f"ใช้พอร์ตที่จัดไว้ในแท็บก่อนหน้า (ไม่มีก็ใช้พอร์ตปานกลาง): "
               f"ผลตอบแทน {s['exp_return']:.2f}%  ความผันผวน {s['volatility']:.2f}%")
    c = st.columns(3)
    initial = c[0].number_input("เงินตั้งต้น (บาท)", 0, 100_000_000, 100_000, 10_000)
    monthly = c[1].number_input("ออมเพิ่มต่อเดือน (บาท)", 0, 1_000_000, 5_000, 1_000)
    years = c[2].slider("ระยะเวลา (ปี)", 1, 40, 10)
    table_mc, final = pc.monte_carlo(s["exp_return"], s["volatility"], initial, monthly, years)
    fig = go.Figure()
    fig.add_scatter(x=table_mc["year"], y=table_mc["p90"], name="เหตุการณ์ดี (P90)", line=dict(width=1))
    fig.add_scatter(x=table_mc["year"], y=table_mc["p50"], name="กลาง (P50)", line=dict(width=3))
    fig.add_scatter(x=table_mc["year"], y=table_mc["p10"], name="เหตุการณ์แย่ (P10)", line=dict(width=1))
    fig.add_scatter(x=table_mc["year"], y=table_mc["contributed"], name="เงินที่ใส่ไปรวม", line=dict(dash="dash"))
    fig.update_layout(xaxis_title="ปี", yaxis_title="บาท", height=450)
    st.plotly_chart(fig, use_container_width=True)
    contributed = table_mc["contributed"].iloc[-1]
    r = st.columns(4)
    r[0].metric("P10", f"{np.percentile(final, 10):,.0f}")
    r[1].metric("P50", f"{np.percentile(final, 50):,.0f}")
    r[2].metric("P90", f"{np.percentile(final, 90):,.0f}")
    r[3].metric("โอกาสมูลค่า > เงินที่ใส่ไป", f"{(final > contributed).mean() * 100:.0f}%")

# ------------------------------------------------------------------ 5) เกี่ยวกับโครงงาน
with tab5:
    st.subheader("เกี่ยวกับโครงงาน")
    st.markdown("""
**ทีม:** อ้วนกลมอารมณ์ดี — *เรียนรู้การลงทุนอย่างมีความรู้ วางแผนอย่างมีเป้าหมาย และสร้างความมั่งคั่งในระยะยาว*

| สมาชิก | รหัส |
|---|---|
| นาย ธรรย์ชนก คุณฟอง | 6703591 |
| นาย ศิวกร ตุมกา | 6701361 |
| นาย ชัยวัฒน์ พลสูงเนิน | 6704474 |

**ขอบเขต:** (1) สินทรัพย์ทางการเงิน: อนุพันธ์ ตราสารหนี้ ตราสารทุน อสังหาริมทรัพย์ กองทุนรวม คริปโต
(2) สินทรัพย์ทางเลือก: ทองคำ น้ำมัน คริปโต อสังหาริมทรัพย์ พระเครื่อง นาฬิกา เครื่องประดับ
(3) วิเคราะห์ จำลอง และจัดพอร์ต 3 ระดับความเสี่ยง

**หลักการนับสินทรัพย์ไม่ซ้ำ:** คริปโตและอสังหาริมทรัพย์ที่อยู่ได้ทั้งสองกลุ่มถูกนับเพียงครั้งเดียว
และสินทรัพย์ชนิดเดียวกัน (เช่น ทองคำแท่ง/ทองรูปพรรณ/กองทุนทอง) ถูกรวมเพื่อตรวจเพดานน้ำหนัก
""")

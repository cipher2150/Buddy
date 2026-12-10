import streamlit as st
from common import analyze, fleet_summary, get_data

st.set_page_config(page_title="AfterTreatment Health Monitor", page_icon="🛠️", layout="wide")
st.title("AfterTreatment Health Monitor")
st.caption("Condition monitoring and failure analysis for SCR + DPF on high-power diesel engines. "
           "All data in this demo is **simulated**.")

left, right = st.columns([3, 2])
with left:
    st.markdown("""
**SCR (Selective Catalytic Reduction)** injects DEF/AdBlue (32.5 % urea) into the exhaust. It decomposes to
ammonia, which reduces NOx to N₂ and water on the catalyst. Conversion efficiency
**η = 1 − NOx_out / NOx_in** is high only in a temperature window (≈ 250–450 °C).

**DPF (Diesel Particulate Filter)** traps soot. Back-pressure (ΔP) rises as soot loads and is burnt off by
passive or active **regeneration**.

This app computes η, detects anomalies, classifies the fault and estimates **Remaining Useful Life (RUL)**
for five fault modes: catalyst aging, DEF injector clog, NOx sensor drift, DPF overload and DPF crack.
""")
with right:
    st.markdown("""
<svg viewBox="0 0 520 170" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="12"
     role="img" aria-label="Exhaust path: engine, DPF, DEF dosing, SCR catalyst, tailpipe, with sensors">
 <defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
  <path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
 <rect x="5" y="60" width="80" height="50" rx="6" fill="#d9e2ec"/><text x="45" y="90" text-anchor="middle">Engine</text>
 <rect x="125" y="60" width="90" height="50" rx="6" fill="#fde2c4"/><text x="170" y="84" text-anchor="middle">DPF</text>
 <text x="170" y="100" text-anchor="middle" font-size="10">soot, ΔP</text>
 <rect x="300" y="60" width="110" height="50" rx="6" fill="#c9ecd9"/>
 <text x="355" y="84" text-anchor="middle">SCR catalyst</text>
 <text x="355" y="100" text-anchor="middle" font-size="10">NOx → N₂ + H₂O</text>
 <line x1="85" y1="85" x2="123" y2="85" stroke="#555" marker-end="url(#a)"/>
 <line x1="215" y1="85" x2="298" y2="85" stroke="#555" marker-end="url(#a)"/>
 <line x1="410" y1="85" x2="500" y2="85" stroke="#555" marker-end="url(#a)"/><text x="470" y="78">out</text>
 <rect x="232" y="10" width="56" height="26" rx="4" fill="#cfe0ff"/><text x="260" y="27" text-anchor="middle">DEF</text>
 <line x1="260" y1="36" x2="260" y2="83" stroke="#2b6cb0" stroke-dasharray="4" marker-end="url(#a)"/>
 <text x="228" y="130" font-size="10">T_scr_in, NOx_in</text><circle cx="250" cy="85" r="4" fill="#c53030"/>
 <text x="420" y="130" font-size="10">NOx_out</text><circle cx="440" cy="85" r="4" fill="#c53030"/>
 <text x="5" y="160" font-size="10" fill="#555">● sensors   ⇢ urea dosing (cmd vs actual)</text>
</svg>""", unsafe_allow_html=True)

df, source = get_data()
st.subheader("Fleet KPI summary")
st.caption(f"Data source: {source}")
with st.spinner("Running models on fleet…"):
    summary = fleet_summary(analyze(df))
c = st.columns(4)
c[0].metric("Engines", len(summary))
c[1].metric("In alarm", int((summary.status == "ALARM").sum()))
c[2].metric("Median η (24 h)", f"{summary.eta_24h.median():.2f}")
c[3].metric("Min predicted RUL", f"{summary.rul_p50_h.min():.0f} h")
st.dataframe(summary, hide_index=True, use_container_width=True,
             column_config={"confidence": st.column_config.ProgressColumn(min_value=0, max_value=1)})
st.info("Use the pages in the sidebar: **Analyze data → Fault diagnosis → RUL → Model card**.")

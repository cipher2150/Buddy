import pandas as pd
import streamlit as st
from common import alarm_spans, analyze, engine_picker, get_data, load_sample, validate
from plotly.subplots import make_subplots

st.set_page_config(page_title="Analyze data", layout="wide")
st.title("Analyze data")


@st.cache_data
def sample_csv() -> bytes:
    s = load_sample()
    return s[s.engine_id.isin(sorted(s.engine_id.unique())[:2])].to_csv(index=False).encode()


src = st.radio("Data source", ["Bundled sample", "Upload CSV"], horizontal=True)
st.download_button("Download sample CSV (2 engines)", sample_csv(), "aftertreatment_sample.csv", "text/csv")
if src == "Upload CSV":
    up = st.file_uploader("CSV with 1-minute data (schema: see Model card)", type="csv")
    if up is not None:
        try:
            raw = pd.read_csv(up)
        except Exception as e:  # malformed file: show it, don't crash the app
            st.error(f"Could not read CSV: {e}")
            st.stop()
        clean, errors, warnings = validate(raw)
        for w in warnings:
            st.warning(w)
        if errors:
            for e in errors:
                st.error(e)
            st.stop()
        st.session_state["data"], st.session_state["source"] = clean, f"Upload: {up.name}"
        st.success(f"Loaded {len(clean):,} rows, {clean.engine_id.nunique()} engine(s).")
elif st.session_state.get("source", "").startswith("Upload"):
    st.session_state["data"], st.session_state["source"] = load_sample(), "Bundled sample (simulated)"

df, source = get_data()
st.caption(f"Data source: {source}")
engine = engine_picker(df)
raw = df[df.engine_id == engine].iloc[::2]  # 2-min resolution is plenty for plotting
pred = analyze(df).query("engine_id == @engine")

fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                    subplot_titles=["NOx conversion efficiency η", "SCR inlet temperature [°C]", "NOx [ppm]",
                                    "DEF dosing [ml/h]", "DPF soot [g] and ΔP [kPa]"],
                    specs=[[{}], [{}], [{}], [{}], [{"secondary_y": True}]])
fig.add_scatter(x=pred.timestamp, y=pred.eta_mean_1h, name="η (1 h mean)", row=1, col=1)
fig.add_scatter(x=pred.timestamp, y=pred.eta_mean_24h, name="η (24 h mean)", row=1, col=1)
fig.add_scatter(x=raw.timestamp, y=raw.T_scr_in_C, name="T_scr_in", row=2, col=1)
fig.add_scatter(x=raw.timestamp, y=raw.NOx_in_ppm, name="NOx in", row=3, col=1)
fig.add_scatter(x=raw.timestamp, y=raw.NOx_out_ppm, name="NOx out", row=3, col=1)
fig.add_scatter(x=raw.timestamp, y=raw.def_dosing_cmd_mlph, name="dosing cmd", row=4, col=1)
fig.add_scatter(x=raw.timestamp, y=raw.def_dosing_actual_mlph, name="dosing actual", row=4, col=1)
fig.add_scatter(x=raw.timestamp, y=raw.dpf_soot_g, name="soot", row=5, col=1)
fig.add_scatter(x=raw.timestamp, y=raw.dpf_dp_kPa, name="ΔP", row=5, col=1, secondary_y=True, opacity=0.5)
starts = raw[(raw.regen_active == 1) & (raw.regen_active.shift(fill_value=0) == 0)]
fig.add_scatter(x=starts.timestamp, y=starts.dpf_soot_g, mode="markers", name="regen start",
                marker={"symbol": "triangle-down", "size": 9, "color": "black"}, row=5, col=1)
for a, b in alarm_spans(pred.timestamp, pred.alarm.to_numpy()):
    fig.add_vrect(x0=a, x1=b, fillcolor="red", opacity=0.12, line_width=0)
fig.update_layout(height=1100, legend={"orientation": "h", "y": 1.04}, margin={"t": 60})
st.plotly_chart(fig, use_container_width=True)
st.caption("Red shading = persistent anomaly alarm (IsolationForest or robust z-score, ≥ 50 % of last 6 h).")

if "fault_type" in df.columns:
    truth = df[df.engine_id == engine].iloc[0]
    st.caption(f"Ground truth (simulation label): **{truth.fault_type}**, onset {truth.fault_onset_time}")

report = analyze(df).drop(columns=["warmup"])
st.download_button("Download analysis report (CSV, all engines)", report.to_csv(index=False).encode(),
                   "aftertreatment_report.csv", "text/csv")

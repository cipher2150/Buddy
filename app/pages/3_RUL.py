import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import analyze, engine_picker, get_data, recommendation

from core.models import RUL_CAP_H

st.set_page_config(page_title="Remaining Useful Life", layout="wide")
st.title("Remaining Useful Life (RUL)")

df, source = get_data()
st.caption(f"Data source: {source}")
engine = engine_picker(df)
p = analyze(df).query("engine_id == @engine and not warmup")
last = p.iloc[-1]

c = st.columns(3)
c[0].metric("Predicted RUL (median)", f"{last.rul_p50:.0f} h" + ("+" if last.rul_p50 >= RUL_CAP_H - 1 else ""))
c[1].metric("80 % interval", f"{last.rul_p10:.0f} – {last.rul_p90:.0f} h")
c[2].metric("Diagnosis", last.predicted_fault)
st.success(f"**Maintenance recommendation:** {recommendation(last.predicted_fault, last.rul_p50)}")

fig = go.Figure()
fig.add_scatter(x=p.timestamp, y=p.rul_p90, line={"width": 0}, showlegend=False, hoverinfo="skip")
fig.add_scatter(x=p.timestamp, y=p.rul_p10, fill="tonexty", line={"width": 0}, name="80 % conformal band",
                fillcolor="rgba(31,119,180,0.25)")
fig.add_scatter(x=p.timestamp, y=p.rul_p50, name="Predicted RUL (P50)", line={"color": "#1f77b4"})
if "rul_hours" in df.columns:
    truth = df[df.engine_id == engine].set_index("timestamp").rul_hours.reindex(p.timestamp)
    if truth.notna().any():
        fig.add_scatter(x=p.timestamp, y=np.minimum(truth, RUL_CAP_H), name="True RUL (capped, simulated)",
                        line={"dash": "dash", "color": "black"})
fig.update_layout(title=f"RUL estimate (capped at {RUL_CAP_H:.0f} h = 'no failure in sight')",
                  yaxis_title="hours", height=420)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Degradation trend")
t_h = (p.timestamp - p.timestamp.iloc[0]).dt.total_seconds().to_numpy() / 3600
recent = t_h > t_h[-1] - 72
trend = go.Figure()
for col, name in [("eta_mean_24h", "η 24 h mean"), ("dosing_ratio_mean_1h", "dosing ratio")]:
    trend.add_scatter(x=p.timestamp, y=p[col], name=name)
    k, b = np.polyfit(t_h[recent], p[col].to_numpy()[recent], 1)
    trend.add_scatter(x=p.timestamp[recent], y=k * t_h[recent] + b, name=f"{name} trend (72 h): {k * 24:+.3f}/day",
                      line={"dash": "dot"})
trend.add_scatter(x=p.timestamp, y=p.dp_residual_mean_6h, name="ΔP residual 6 h [kPa]", yaxis="y2")
trend.update_layout(height=380, yaxis={"title": "ratio"}, yaxis2={"title": "kPa", "overlaying": "y", "side": "right"})
st.plotly_chart(trend, use_container_width=True)
st.caption("80 % band: quantile gradient boosting (P10/P90) adjusted by a Mondrian conformal (CQR) margin for the "
           "predicted fault type, calibrated on held-out engines. Simulated data only.")

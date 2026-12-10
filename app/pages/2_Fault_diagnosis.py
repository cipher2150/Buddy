import pandas as pd
import plotly.express as px
import streamlit as st
from common import analyze, engine_features, engine_picker, get_data, load_models

st.set_page_config(page_title="Fault diagnosis", layout="wide")
st.title("Fault diagnosis")

df, source = get_data()
st.caption(f"Data source: {source}")
engine = engine_picker(df)
pred = analyze(df).query("engine_id == @engine and not warmup")
models = load_models()

pcols = [c for c in pred.columns if c.startswith("p_")]
long = pred.melt("timestamp", pcols, "fault", "probability")
long["fault"] = long.fault.str[2:]
fig = px.area(long, x="timestamp", y="probability", color="fault", title="Predicted fault probabilities over time")
fig.update_layout(height=420, yaxis_range=[0, 1])
st.plotly_chart(fig, use_container_width=True)

last = pred.iloc[-1]
c = st.columns(3)
c[0].metric("Current diagnosis", last.predicted_fault)
c[1].metric("Confidence", f"{last[f'p_{last.predicted_fault}']:.0%}")
c[2].metric("Status", "ALARM" if last.alarm else "OK")

st.subheader("Top features driving the diagnosis")
times = pred.timestamp.tolist()
t = st.select_slider("Time", options=times, value=times[-1], format_func=lambda x: f"{x:%Y-%m-%d %H:%M}")
feat = engine_features(df, engine)
row = feat.iloc[(feat.timestamp - t).abs().argmin()]
ref = models["healthy_ref"]
drivers = pd.DataFrame([
    {"feature": f, "value": float(row[f]), "healthy median": ref["median"][f],
     "deviation (σ)": (float(row[f]) - ref["median"][f]) / ref["std"][f], "global importance": imp}
    for f, imp in models["importance"].items()])
drivers["driver score"] = drivers["deviation (σ)"].abs() * drivers["global importance"]
drivers = drivers.sort_values("driver score", ascending=False).head(10)
st.plotly_chart(px.bar(drivers, x="driver score", y="feature", orientation="h",
                       title="|deviation from healthy fleet| × permutation importance")
                .update_layout(yaxis={"autorange": "reversed"}, height=380), use_container_width=True)
st.dataframe(drivers.round(4), hide_index=True, use_container_width=True)

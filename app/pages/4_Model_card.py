import pandas as pd
import plotly.express as px
import streamlit as st
from common import REQUIRED, load_metrics

st.set_page_config(page_title="Model card", layout="wide")
st.title("Model card")
m = load_metrics()
st.warning("All training and demo data is **simulated** by a physics-inspired model. "
           "Metrics do not transfer to real engines without retraining on ECU data.")

c = st.columns(4)
c[0].metric("Fault F1 (macro)", f"{m['classification']['f1_macro']:.3f}")
c[1].metric("RUL MAE (last 200 h)", f"{m['rul']['mae_h']:.1f} h")
c[2].metric("RUL RMSE (last 200 h)", f"{m['rul']['rmse_h']:.1f} h")
c[3].metric("Median detection lead time", f"{m['anomaly']['lead_time_h_median']} h")

cl = m["classification"]
st.plotly_chart(px.imshow(cl["confusion_matrix"], x=cl["labels"], y=cl["labels"], text_auto=True,
                          color_continuous_scale="Blues", labels={"x": "predicted", "y": "true"},
                          title="Confusion matrix (out-of-fold, GroupKFold by engine)"), use_container_width=True)
st.subheader("metrics.json")
st.json(m, expanded=False)

st.subheader("Models")
st.markdown(f"""
- **Anomaly detection:** IsolationForest on healthy engines + robust z-score (median/MAD) of key health
  indicators; an alarm needs ≥ 50 % anomalous samples in the last 6 h.
- **Fault classification:** HistGradientBoostingClassifier, 6 classes, on window features (rolling
  mean/std/slope over 1/6/24 h, temperature-band fractions, regeneration rate).
- **RUL:** three HistGradientBoostingRegressors (quantile loss 0.1/0.5/0.9), band calibrated by Mondrian
  conformalized quantile regression (per predicted fault); target capped at
  {m['rul']['cap_h']:.0f} h.
- **Validation:** {m['data']['cv']}, {m['data']['engines']} engines, {m['data']['training_rows']:,} windows
  (every {m['data']['stride_min']} min).
""")
mond, glob = m["rul"]["conformal_mondrian"], m["rul"]["conformal_global"]
cov_lo, cov_hi = min(mond["coverage_by_true_fault"].values()), max(mond["coverage_by_true_fault"].values())
glob_lo, glob_hi = min(glob["coverage_by_true_fault"].values()), max(glob["coverage_by_true_fault"].values())
st.subheader("RUL interval: conformal margins per predicted fault")
st.dataframe(
    pd.DataFrame({"margin (h, each side)": mond["margins_h"],
                  "held-out coverage (by predicted fault)": mond["coverage_by_predicted_fault"]}).round(3),
    use_container_width=True)
st.subheader("Assumptions & limitations")
st.markdown(f"""
- 1-minute sampling; rolling windows are counted in samples.
- One fault per engine, gradual degradation; abrupt failures and combined faults are not modelled.
- Rows before fault onset are labelled *healthy*, so early-stage faults (especially DPF overload) are
  hard to separate from healthy — see the confusion matrix.
- The 80 % RUL band uses **Mondrian CQR**: one conformal margin per *predicted* fault type (the raw quantile
  band covered only {m['rul']['p10_p90_coverage_raw']:.0%}). Coverage on held-out engines is
  {mond['coverage_heldout_engines']:.0%}, and {cov_lo:.0%}–{cov_hi:.0%} per true fault type (one global
  margin: {glob_lo:.0%}–{glob_hi:.0%}). Coverage is an average over rows near failure, not a per-engine guarantee,
  and each category is calibrated on only about 5 engines, so per-category coverage is noisy.
- Detection lead time is measured from the first post-onset alarm; {m['anomaly']['missed']} of
  {m['anomaly']['faulty_engines']} faulty engines were missed and {m['anomaly']['engines_with_pre_onset_alarm']}
  raised a false alarm before onset.
""")
st.subheader("Upload schema")
st.code(", ".join(REQUIRED) + "\n# optional: fault_type, fault_onset_time, failure_time, rul_hours", language="text")

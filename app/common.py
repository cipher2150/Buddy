"""Shared app helpers: cached loading, CSV validation, analysis pipeline, plotting utilities."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.features import build_features  # noqa: E402
from core.models import predict_all  # noqa: E402
from sim.simulator import SIGNALS  # noqa: E402

STRIDE_MIN = 10  # model inference every 10 min keeps memory and plot size small
MAX_ROWS = 1_500_000  # ~350 MB budget on Render free tier
MIN_ENGINE_ROWS = 1440  # 24 h: the longest feature window
REQUIRED = ["engine_id", "timestamp", *SIGNALS]
RANGES = {"load_pct": (0, 110), "T_scr_in_C": (-40, 900), "NOx_in_ppm": (0, 5000), "NOx_out_ppm": (0, 5000),
          "dpf_dp_kPa": (0, 100)}


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """Check an uploaded frame against the schema. Returns (clean df or None, errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return None, [f"Missing required columns: {', '.join(missing)}"], []
    if len(df) > MAX_ROWS:
        return None, [f"Too many rows ({len(df):,}); the limit is {MAX_ROWS:,}."], []
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df.timestamp.isna().any():
        errors.append(f"{int(df.timestamp.isna().sum())} timestamps could not be parsed (use ISO 8601).")
    for c in SIGNALS:
        num = pd.to_numeric(df[c], errors="coerce")
        bad = num.isna() & df[c].notna()
        if bad.any():
            errors.append(f"Column '{c}' has {int(bad.sum())} non-numeric values.")
        df[c] = num.astype("float32")
    if errors:
        return None, errors, warnings
    df["engine_id"] = df["engine_id"].astype(str)
    df = df.sort_values(["engine_id", "timestamp"], kind="stable").drop_duplicates(["engine_id", "timestamp"])
    df["regen_active"] = (df["regen_active"].fillna(0) > 0.5).astype(np.int8)

    nan_frac = df[SIGNALS].isna().mean().max()
    if nan_frac > 0.05:
        return None, [f"Too many missing values ({nan_frac:.0%} in the worst column; max 5%)."], warnings
    if nan_frac > 0:
        warnings.append("Missing values were forward-filled within each engine.")
        df[SIGNALS] = df.groupby("engine_id")[SIGNALS].ffill().bfill()

    dt = df.groupby("engine_id").timestamp.diff().dt.total_seconds().groupby(df.engine_id).median()
    off = dt[(dt < 50) | (dt > 70)]
    if len(off):
        errors.append(f"Sampling must be 1 minute; engines {', '.join(off.index[:5])} have a median "
                      f"interval of {off.iloc[0]:.0f} s. Resample to 1 min before uploading.")
    for c, (lo, hi) in RANGES.items():
        n_out = int((~df[c].between(lo, hi)).sum())
        if n_out:
            warnings.append(f"{n_out} values of '{c}' are outside the plausible range [{lo}, {hi}].")
    sizes = df.engine_id.value_counts()
    short = sizes[sizes < MIN_ENGINE_ROWS].index
    if len(short):
        warnings.append(f"Dropped {len(short)} engine(s) with < 24 h of data: {', '.join(short[:5])}.")
        df = df[~df.engine_id.isin(short)]
    if df.empty:
        errors.append("No engine has at least 24 h of 1-minute data.")
    return (None if errors else df.reset_index(drop=True)), errors, warnings


@st.cache_resource
def load_models() -> dict:
    return joblib.load(ROOT / "models" / "models.joblib")


@st.cache_resource
def load_metrics() -> dict:
    return json.loads((ROOT / "models" / "metrics.json").read_text())


@st.cache_data
def load_sample() -> pd.DataFrame:
        # row group by row group: avoids holding the whole Arrow table and its pandas copy at once
    pf = pq.ParquetFile(ROOT / "data" / "sample.parquet")
    df = pd.concat([pf.read_row_group(i).to_pandas() for i in range(pf.num_row_groups)], ignore_index=True)
    df["engine_id"] = df["engine_id"].astype(str)
    return df


@st.cache_data(max_entries=2)
def analyze(df: pd.DataFrame) -> pd.DataFrame:
    """Features + model outputs at STRIDE_MIN resolution, joined with key signals for plotting."""
    models = load_models()
    # one engine at a time: peak memory scales with the longest engine, not the fleet (350 MB budget)
    feat = pd.concat([build_features(g).iloc[::STRIDE_MIN].copy() for _, g in df.groupby("engine_id", sort=True)],
                     ignore_index=True)
    preds = predict_all(models, feat, STRIDE_MIN)
    keep = ["eta_mean_1h", "eta_mean_24h", "dosing_ratio_mean_1h", "dp_residual_mean_6h", "dpf_soot_g_mean_24h"]
    out = pd.concat([preds, feat[keep]], axis=1)
    out["warmup"] = feat.groupby("engine_id", observed=True).cumcount().to_numpy() * STRIDE_MIN < MIN_ENGINE_ROWS
    out["engine_id"] = out["engine_id"].astype(str)
    return out


@st.cache_data(max_entries=2)
def engine_features(df: pd.DataFrame, engine: str) -> pd.DataFrame:
    """Full feature table for a single engine (for the diagnosis drivers view)."""
    feat = build_features(df[df.engine_id == engine])
    return feat.iloc[::STRIDE_MIN].reset_index(drop=True)


def get_data() -> tuple[pd.DataFrame, str]:
    if "data" not in st.session_state:
        st.session_state["data"], st.session_state["source"] = load_sample(), "Bundled sample (simulated)"
    return st.session_state["data"], st.session_state["source"]


def engine_picker(df: pd.DataFrame) -> str:
    engines = sorted(df.engine_id.unique())
    default = st.session_state.get("engine", engines[0])
    idx = engines.index(default) if default in engines else 0
    st.session_state["engine"] = st.sidebar.selectbox("Engine", engines, index=idx)
    return st.session_state["engine"]


def alarm_spans(ts: pd.Series, flag: np.ndarray) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous True runs -> (start, end) intervals, so charts draw a few shapes, not thousands."""
    f = np.r_[False, np.asarray(flag, bool), False]
    edges = np.flatnonzero(np.diff(f.astype(np.int8)))
    t = ts.to_numpy()
    return [(t[a], t[min(b, len(t) - 1)]) for a, b in zip(edges[::2], edges[1::2], strict=False)]


def engine_status(p: pd.DataFrame) -> dict:
    last = p.iloc[-1]
    return {"engine_id": last.engine_id, "status": "ALARM" if last.alarm else "OK",
            "predicted_fault": last.predicted_fault, "confidence": float(p[f"p_{last.predicted_fault}"].iloc[-1]),
            "rul_p50_h": round(float(last.rul_p50), 1), "eta_24h": round(float(last.eta_mean_24h), 3),
            "alarm_hours": round(float(p.alarm.sum()) * STRIDE_MIN / 60, 1)}


def fleet_summary(preds: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([engine_status(g) for _, g in preds.groupby("engine_id")])


RECOMMEND = {
    "healthy": "No action. Continue routine monitoring.",
    "catalyst_aging": "Plan SCR catalyst replacement; verify with a reference-temperature conversion test.",
    "injector_clog": "Inspect/clean the DEF injector nozzle and check dosing-line filter and pump pressure.",
    "nox_sensor_drift": "Cross-check NOx sensor against a portable analyser; recalibrate or replace the sensor.",
    "dpf_overload": "Schedule a forced (parked) regeneration; if it fails, remove the DPF for cleaning.",
    "dpf_crack": "Inspect the DPF substrate for cracks/melting; check for soot downstream (smoke opacity).",
}


def recommendation(fault: str, rul_h: float) -> str:
    if fault == "healthy":
        return RECOMMEND[fault]
    urgency = "URGENT (within 24 h)" if rul_h < 24 else "Soon (within 1 week)" if rul_h < 168 else "Next planned stop"
    return f"{urgency}: {RECOMMEND[fault]}"

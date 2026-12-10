"""Model helpers shared by training and the app: labels, anomaly scoring, alarms, inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

CLASSES = ["healthy", "catalyst_aging", "injector_clog", "nox_sensor_drift", "dpf_overload", "dpf_crack"]
RUL_CAP_H = 200.0  # piecewise-linear RUL target: "far from failure" is clipped to this
Z_FEATURES = ["eta_mean_6h", "dosing_ratio_mean_6h", "dp_residual_mean_6h", "dpf_soot_g_mean_24h",
              "regen_per_day_24h"]
# IsolationForest sees only load-independent health indicators, not raw operating-point signals
ANOMALY_FEATURES = [f"{s}_{st}_{w}" for s in ["eta", "dosing_ratio", "dp_residual"] for st in ["mean", "std"]
                    for w in ["6h", "24h"]] + ["dpf_soot_g_mean_24h", "regen_per_day_24h"]
GLOBAL_MARGIN = "_global"  # Mondrian CQR fallback key
NON_MODEL_FEATURES = {"regen_count_total"}  # grows with runtime: would leak engine age into models


def state_labels(raw: pd.DataFrame) -> np.ndarray:
    """Row label: the engine's fault type once the fault has started, else 'healthy'. Time/space O(n)."""
    started = raw.timestamp.to_numpy() >= raw.fault_onset_time.to_numpy()  # NaT compares False
    return np.where(started, raw.fault_type.astype(str).to_numpy(), "healthy")


def stride_mask(feat: pd.DataFrame, stride_min: int) -> np.ndarray:
    """Keep every stride-th minute per engine (the first 24 h are dropped: windows not yet full)."""
    k = feat.groupby("engine_id", observed=True).cumcount().to_numpy()
    return (k % stride_min == 0) & (k >= 1440)


def robust_z(X: pd.DataFrame, med: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Max |robust z| over Z_FEATURES vs a healthy-fleet median/MAD reference. Time/space O(n)."""
    return np.abs((X[Z_FEATURES].to_numpy() - med) / scale).max(axis=1)


def anomaly_flags(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row IsolationForest score, robust-z score and combined anomaly flag."""
    if_score = -bundle["iforest"].score_samples(X[bundle["features"]])  # higher = more anomalous
    z = robust_z(X, bundle["z_median"], bundle["z_scale"])
    flag = (if_score > bundle["if_threshold"]) | (z > bundle["z_threshold"])
    return pd.DataFrame({"if_score": if_score, "z_max": z, "anomaly": flag}, index=X.index)


def persistent_alarm(engine_id: pd.Series, flag: pd.Series, stride_min: int, persist_h: float = 6.0) -> np.ndarray:
    """Alarm when >= 50 % of the last persist_h hours are anomalous (debounces single blips)."""
    w = max(int(persist_h * 60 / stride_min), 1)
    frac = flag.astype(float).groupby(engine_id.to_numpy(), observed=True).transform(
        lambda s: s.rolling(w, min_periods=w).mean())
    return (frac >= 0.5).to_numpy()


def conformal_margin(margins: dict[str, float], category: np.ndarray | pd.Series) -> np.ndarray:
    """Per-row Mondrian CQR margin by predicted fault; unseen/small categories get the global margin."""
    return pd.Series(np.asarray(category)).map(margins).fillna(margins[GLOBAL_MARGIN]).to_numpy(float)


def predict_all(models: dict, feat: pd.DataFrame, stride_min: int) -> pd.DataFrame:
    """Run anomaly, classifier and RUL quantile models on a (strided) feature table."""
    X = feat[models["features"]]
    out = feat[["engine_id", "timestamp"]].copy()
    out = out.join(anomaly_flags(models["anomaly"], feat))
    out["alarm"] = persistent_alarm(out.engine_id, out.anomaly, stride_min)
    proba = models["classifier"].predict_proba(X)
    for i, c in enumerate(models["classifier"].classes_):
        out[f"p_{c}"] = proba[:, i]
    out["predicted_fault"] = models["classifier"].classes_[proba.argmax(1)]
    q = {k: np.clip(m.predict(X), 0, RUL_CAP_H) for k, m in models["rul"].items()}
    p10, p50, p90 = np.sort(np.c_[q["q10"], q["q50"], q["q90"]], axis=1).T
    # Mondrian CQR margins calibrated in scripts/train.py; a negative margin narrows the band,
    # so keep P50 inside it
    m = conformal_margin(models.get("rul_conformal_q", {GLOBAL_MARGIN: 0.0}), out["predicted_fault"].to_numpy())
    out["rul_p50"] = p50
    out["rul_p10"] = np.clip(np.minimum(p10 - m, p50), 0, RUL_CAP_H)
    out["rul_p90"] = np.clip(np.maximum(p90 + m, p50), 0, RUL_CAP_H)
    return out

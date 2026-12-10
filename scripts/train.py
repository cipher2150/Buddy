"""Train all models on a simulated fleet and write models/*.joblib + models/metrics.json.

Usage: python scripts/train.py   (simulates the fleet from config.yaml in memory, ~2 min)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.features import build_features, feature_columns  # noqa: E402
from core.models import (  # noqa: E402
    ANOMALY_FEATURES,
    CLASSES,
    GLOBAL_MARGIN,
    NON_MODEL_FEATURES,
    RUL_CAP_H,
    Z_FEATURES,
    anomaly_flags,
    conformal_margin,
    persistent_alarm,
    state_labels,
    stride_mask,
)
from sim.simulator import load_config, simulate_fleet  # noqa: E402

STRIDE_MIN = 30
SEED = 0


def clf() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                          class_weight="balanced", random_state=SEED)


def reg(q: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=200, random_state=SEED)


CQR_ALPHA = 0.2  # target 80 % interval


def cqr_margin(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float = CQR_ALPHA) -> float:
    """CQR margin (Romano et al. 2019): finite-sample (1 - alpha) quantile of max(lo - y, y - hi)."""
    s = np.maximum(lo - y, y - hi)
    level = min(np.ceil((len(s) + 1) * (1 - alpha)) / len(s), 1.0)
    return float(np.quantile(s, level))


MONDRIAN_MIN_N = 100  # smaller categories fall back to the global margin


def mondrian_margins(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, cat: np.ndarray,
                     min_n: int = MONDRIAN_MIN_N) -> dict[str, float]:
    """Mondrian CQR: one margin per category (predicted fault), plus a global fallback."""
    out = {GLOBAL_MARGIN: cqr_margin(lo, hi, y)}
    for c in np.unique(cat):
        k = cat == c
        if k.sum() >= min_n:
            out[str(c)] = cqr_margin(lo[k], hi[k], y[k])
    return out


def fit_anomaly(F: pd.DataFrame, feats: list[str]) -> dict:
    iforest = IsolationForest(n_estimators=150, max_samples=1024, random_state=SEED).fit(F[feats])
    med = F[Z_FEATURES].median().to_numpy()
    mad = 1.4826 * (F[Z_FEATURES] - med).abs().median().to_numpy()
    scale = np.maximum(mad, 0.5 * F[Z_FEATURES].std().to_numpy()) + 1e-6  # MAD is 0 for discrete regen counts
    if_threshold = float(np.quantile(-iforest.score_samples(F[feats]), 0.995))
    return {"iforest": iforest, "features": feats, "if_threshold": if_threshold,
            "z_median": med, "z_scale": scale, "z_threshold": 6.0}


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    raw = simulate_fleet(cfg).sort_values(["engine_id", "timestamp"], kind="stable").reset_index(drop=True)
    feat = build_features(raw, cfg["physics"]["dp_a"], cfg["physics"]["dp_b"])
    feats = [c for c in feature_columns(feat) if c not in NON_MODEL_FEATURES]
    m = stride_mask(feat, STRIDE_MIN)
    F, R = feat[m].reset_index(drop=True), raw[m].reset_index(drop=True)
    del raw, feat
    y = state_labels(R)
    rul = np.minimum(R.rul_hours.fillna(RUL_CAP_H).to_numpy(), RUL_CAP_H)
    groups = R.engine_id.astype(str).to_numpy()
    print(f"training rows: {len(F):,}, features: {len(feats)}")

    # --- classifier + RUL, out-of-fold by engine
    oof_pred = np.empty(len(F), dtype=object)
    oof_rul = np.zeros((len(F), 3))
    gkf = GroupKFold(n_splits=5)
    for k, (tr, te) in enumerate(gkf.split(F, y, groups)):
        oof_pred[te] = clf().fit(F.loc[tr, feats], y[tr]).predict(F.loc[te, feats])
        for j, q in enumerate([0.1, 0.5, 0.9]):
            oof_rul[te, j] = np.clip(reg(q).fit(F.loc[tr, feats], rul[tr]).predict(F.loc[te, feats]), 0, RUL_CAP_H)
        print(f"fold {k}: done")
    oof_rul.sort(axis=1)

    f1 = f1_score(y, oof_pred, average="macro")
    cm = confusion_matrix(y, oof_pred, labels=CLASSES)
    near = rul < RUL_CAP_H  # rows of faulty engines within the last 200 h
    rul_metrics = {
        "mae_h": float(mean_absolute_error(rul[near], oof_rul[near, 1])),
        "rmse_h": float(np.sqrt(mean_squared_error(rul[near], oof_rul[near, 1]))),
        "mae_all_rows_h": float(mean_absolute_error(rul, oof_rul[:, 1])),
        "p10_p90_coverage_raw": float(np.mean((rul[near] >= oof_rul[near, 0]) & (rul[near] <= oof_rul[near, 2]))),
    }

    # --- conformalized quantile regression (CQR) on out-of-fold predictions, rows near failure.
    # Honest estimate: calibrate on half the engines, measure coverage on the other half, and swap.
    # Mondrian variant: one margin per *predicted* fault (what is known at inference time).
    lo, hi, yt, g = oof_rul[near, 0], oof_rul[near, 2], rul[near], groups[near]
    cat, true = oof_pred[near].astype(str), R.fault_type.astype(str).to_numpy()[near]
    half = np.isin(g, np.unique(g)[::2])
    m_glob, m_mond = np.zeros(len(yt)), np.zeros(len(yt))
    for cal in (half, ~half):
        m_glob[~cal] = cqr_margin(lo[cal], hi[cal], yt[cal])
        m_mond[~cal] = conformal_margin(mondrian_margins(lo[cal], hi[cal], yt[cal], cat[cal]), cat[~cal])

    def report(margin: np.ndarray) -> dict:
        inside = pd.Series((yt >= lo - margin) & (yt <= hi + margin))
        return {"coverage_heldout_engines": round(float(inside.mean()), 3),
                "mean_width_h": round(float(np.mean(hi - lo + 2 * margin)), 1),
                "coverage_by_true_fault": inside.groupby(true).mean().round(3).to_dict(),
                "coverage_by_predicted_fault": inside.groupby(cat).mean().round(3).to_dict()}

    rul_conformal_q = mondrian_margins(lo, hi, yt, cat)  # final margins use all faulty engines
    rul_metrics |= {"conformal_target_coverage": 1 - CQR_ALPHA, "raw_mean_width_h": float(np.mean(hi - lo)),
                    "conformal_global": report(m_glob) | {"margin_h": round(cqr_margin(lo, hi, yt), 2)},
                    "conformal_mondrian": report(m_mond) | {
                        "margins_h": {k: round(v, 2) for k, v in rul_conformal_q.items()},
                        "rows_per_category": pd.Series(cat).value_counts().to_dict(),
                        "min_rows_per_category": MONDRIAN_MIN_N}}

    # --- anomaly detection: train on healthy engines only; false alarms via GroupKFold on them
    healthy_eng = R.fault_type.astype(str).to_numpy() == "healthy"
    H = F[healthy_eng].reset_index(drop=True)
    fa = []
    for tr, te in GroupKFold(n_splits=5).split(H, groups=groups[healthy_eng]):
        b = fit_anomaly(H.loc[tr], ANOMALY_FEATURES)
        flags = anomaly_flags(b, H.loc[te])
        fa.append(persistent_alarm(H.loc[te, "engine_id"], flags.anomaly, STRIDE_MIN))
    false_alarm_rate = float(np.concatenate(fa).mean())
    anomaly = fit_anomaly(H, ANOMALY_FEATURES)

    faulty = ~healthy_eng
    Ff, Rf = F[faulty].reset_index(drop=True), R[faulty].reset_index(drop=True)
    alarm = persistent_alarm(Ff.engine_id, anomaly_flags(anomaly, Ff).anomaly, STRIDE_MIN)
    leads, pre_onset, missed = {}, 0, 0
    for eng, g in Rf.assign(alarm=alarm).groupby("engine_id", observed=True):
        pre_onset += int(g.alarm[g.timestamp < g.fault_onset_time].any())
        hits = g[(g.timestamp >= g.fault_onset_time) & g.alarm]
        if hits.empty:
            missed += 1
            continue
        leads[str(eng)] = (g.failure_time.iloc[0] - hits.timestamp.iloc[0]).total_seconds() / 3600
    lead = np.array(list(leads.values()))
    by_fault = Rf.groupby("engine_id", observed=True).fault_type.first().astype(str)
    lead_by_fault = pd.Series(leads).groupby(by_fault[list(leads)].values).median().round(1).to_dict()

    # --- final fits on all data
    final_clf = clf().fit(F[feats], y)
    rul_models = {f"q{int(q * 100)}": reg(q).fit(F[feats], rul) for q in [0.1, 0.5, 0.9]}
    hold = np.isin(groups, np.unique(groups)[::5])
    pi = permutation_importance(clf().fit(F.loc[~hold, feats], y[~hold]), F.loc[hold, feats], y[hold],
                                scoring="f1_macro", n_repeats=3, random_state=SEED, n_jobs=-1)
    ranked = sorted(zip(feats, pi.importances_mean.round(4).tolist(), strict=True), key=lambda kv: -kv[1])
    importance = dict(ranked[:15])

    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    healthy_ref = {"median": H[feats].median().astype(float).to_dict(),
                   "std": (H[feats].std() + 1e-6).astype(float).to_dict()}
    joblib.dump({"features": feats, "classifier": final_clf, "rul": rul_models, "anomaly": anomaly,
                 "healthy_ref": healthy_ref, "rul_conformal_q": rul_conformal_q,
                 "importance": importance, "stride_min": STRIDE_MIN},
                out / "models.joblib", compress=3)
    metrics = {
        "data": {"engines": int(len(np.unique(groups))), "training_rows": int(len(F)), "stride_min": STRIDE_MIN,
                 "simulated": True, "cv": "GroupKFold(5) by engine_id"},
        "classification": {"f1_macro": round(float(f1), 4), "labels": CLASSES, "confusion_matrix": cm.tolist(),
                           "per_class_f1": dict(zip(CLASSES, f1_score(y, oof_pred, labels=CLASSES,
                                                                       average=None).round(4).tolist(), strict=False))},
        "rul": {k: round(v, 3) if isinstance(v, float) else v for k, v in rul_metrics.items()}
        | {"cap_h": RUL_CAP_H},
        "anomaly": {
            "false_alarm_rate_healthy": round(false_alarm_rate, 4),
            "faulty_engines": int(Rf.engine_id.nunique()), "detected": len(leads), "missed": missed,
            "engines_with_pre_onset_alarm": pre_onset,
            "lead_time_h_median": round(float(np.median(lead)), 1) if len(lead) else None,
            "lead_time_h_min": round(float(lead.min()), 1) if len(lead) else None,
            "lead_time_h_by_fault_median": lead_by_fault,
        },
        "top_features": importance,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("classification", "rul", "anomaly")}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()

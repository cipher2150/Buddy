"""Vectorized feature engineering for SCR/DPF time series (no Python loops over rows).

Input: one or more engines, sorted by (engine_id, timestamp), sampled at 1 minute.
Rolling windows are counted in samples (1 h = 60 rows); this assumes regular 1-min sampling.
n = number of rows, w = window length, k = number of windows/signals (small constants).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = {"1h": 60, "6h": 360, "24h": 1440}
ROLL_SIGNALS = ["eta", "dosing_ratio", "dp_residual", "dpf_soot_g", "T_scr_in_C"]
MIN_NOX_IN_PPM = 50.0


def nox_efficiency(nox_in: np.ndarray, nox_out: np.ndarray, temp: np.ndarray,
                   min_temp: float = 200.0) -> np.ndarray:
    """eta = 1 - NOx_out / NOx_in; NaN where NOx_in is tiny or the catalyst is below light-off temp.

    Time O(n), space O(n).
    """
    nox_in = np.asarray(nox_in, dtype=np.float64)
    valid = (nox_in > MIN_NOX_IN_PPM) & (np.asarray(temp) >= min_temp)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = 1.0 - np.asarray(nox_out, dtype=np.float64) / nox_in
    return np.where(valid, eta, np.nan)


def group_starts(engine_ids: np.ndarray) -> np.ndarray:
    """For each row, the index of the first row of its engine block. Time O(n), space O(n)."""
    ids = pd.factorize(engine_ids)[0]
    is_start = np.r_[True, ids[1:] != ids[:-1]]
    return np.maximum.accumulate(np.where(is_start, np.arange(len(ids)), 0))


def _window_sum(values: np.ndarray, w: int, gstart: np.ndarray) -> np.ndarray:
    """Trailing sum over the last w rows, never crossing an engine boundary.

    Prefix-sum difference: time O(n), space O(n), independent of w.
    """
    cs = np.r_[0.0, np.cumsum(values, dtype=np.float64)]
    i = np.arange(len(values))
    lo = np.maximum(i - w + 1, gstart)
    return cs[i + 1] - cs[lo]


def rolling_stats(y: np.ndarray, w: int, gstart: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NaN-aware trailing mean, std and OLS slope (units per hour) over w rows, per engine.

    Slope = cov(t, y) / var(t) using only valid samples, t in minutes. Rows with < 2 valid
    samples get NaN. Time O(n), space O(n) (a handful of prefix-sum arrays).
    """
    y = np.asarray(y, dtype=np.float64)
    ok = ~np.isnan(y)
    yv = np.where(ok, y, 0.0)
    t = (np.arange(len(y)) - gstart).astype(np.float64)  # local time keeps sums well-conditioned
    tv = np.where(ok, t, 0.0)
    n = _window_sum(ok.astype(np.float64), w, gstart)
    sy, sy2 = _window_sum(yv, w, gstart), _window_sum(yv * yv, w, gstart)
    st, st2, sty = _window_sum(tv, w, gstart), _window_sum(tv * tv, w, gstart), _window_sum(tv * yv, w, gstart)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = sy / n
        var = np.clip(sy2 / n - mean**2, 0, None) * n / (n - 1)
        denom = n * st2 - st**2
        slope = np.where(denom > 0, (n * sty - st * sy) / denom, np.nan) * 60.0
    bad = n < 2
    return np.where(n > 0, mean, np.nan), np.where(bad, np.nan, np.sqrt(var)), np.where(bad, np.nan, slope)


def base_features(df: pd.DataFrame, dp_a: float = 0.4, dp_b: float = 1.2) -> pd.DataFrame:
    """Instantaneous physics features: eta, dosing_ratio, expected dP and its residual.

    Time O(n), space O(n).
    """
    out = pd.DataFrame(index=df.index)
    out["eta"] = nox_efficiency(df.NOx_in_ppm.to_numpy(), df.NOx_out_ppm.to_numpy(), df.T_scr_in_C.to_numpy())
    cmd = df.def_dosing_cmd_mlph.to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["dosing_ratio"] = np.where(cmd > 1.0, df.def_dosing_actual_mlph.to_numpy() / cmd, np.nan)
    dp_expected = df.exhaust_flow_kgph.to_numpy() / 1000 * (dp_a + dp_b * df.dpf_soot_g.to_numpy() / 1000)
    out["dp_residual"] = df.dpf_dp_kPa.to_numpy() - dp_expected
    out["dpf_soot_g"] = df.dpf_soot_g.to_numpy()
    out["T_scr_in_C"] = df.T_scr_in_C.to_numpy()
    return out


def build_features(df: pd.DataFrame, dp_a: float = 0.4, dp_b: float = 1.2) -> pd.DataFrame:
    """Full feature table: base signals + rolling mean/std/slope (1/6/24 h) + temperature bands + regens.

    Gaps (e.g. eta during cold idle) are forward/back-filled within each engine, then 0,
    so the output contains no NaN. Time O(n * k), space O(n * k), k = #features (~55).
    """
    df = df.sort_values(["engine_id", "timestamp"], kind="stable").reset_index(drop=True)
    gstart = group_starts(df.engine_id.to_numpy())
    base = base_features(df, dp_a, dp_b)
    feats: dict[str, np.ndarray] = {}
    for sig in ROLL_SIGNALS:  # loops over a fixed set of signals/windows, not rows
        for name, w in WINDOWS.items():
            m, s, sl = rolling_stats(base[sig].to_numpy(), w, gstart)
            for stat, v in (("mean", m), ("std", s), ("slope", sl)):
                feats[f"{sig}_{stat}_{name}"] = v.astype(np.float32)

    T = df.T_scr_in_C.to_numpy()
    w24 = WINDOWS["24h"]
    n24 = _window_sum(np.ones(len(df)), w24, gstart)
    for band, mask in {"lt200": T < 200, "250_450": (T >= 250) & (T <= 450), "gt500": T > 500}.items():
        feats[f"frac_T_{band}_24h"] = _window_sum(mask.astype(np.float64), w24, gstart) / n24

    regen = df.regen_active.to_numpy().astype(np.int8)
    prev = np.r_[0, regen[:-1]]
    prev[gstart == np.arange(len(df))] = 0
    starts = ((regen == 1) & (prev == 0)).astype(np.float64)
    feats["regen_count_total"] = np.cumsum(starts) - np.r_[0.0, np.cumsum(starts)][gstart]
    feats["regen_per_day_24h"] = _window_sum(starts, w24, gstart) * (w24 / n24)

    num = pd.concat([base.astype(np.float32), pd.DataFrame(feats, index=df.index, dtype=np.float32)], axis=1)
    del base, feats
    key = df["engine_id"].to_numpy()
    num = num.groupby(key).ffill()  # cythonized group fill: no per-group Python lambda / extra copies
    num = num.groupby(key).bfill().fillna(0.0)
    num.insert(0, "timestamp", df["timestamp"].to_numpy())
    num.insert(0, "engine_id", df["engine_id"].to_numpy())
    return num


def feature_columns(feat: pd.DataFrame) -> list[str]:
    return [c for c in feat.columns if c not in ("engine_id", "timestamp")]

"""Physics-inspired simulator for an SCR + DPF aftertreatment fleet (1-minute sampling).

Usage:  python -m sim.simulator --out data/fleet.parquet [--sample]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import lfilter

FAULTS = ["catalyst_aging", "injector_clog", "nox_sensor_drift", "dpf_overload", "dpf_crack"]
SIGNALS = [
    "load_pct", "rpm", "exhaust_flow_kgph", "T_scr_in_C", "NOx_in_ppm", "def_dosing_cmd_mlph",
    "def_dosing_actual_mlph", "NOx_out_ppm", "dpf_soot_g", "dpf_dp_kPa", "regen_active",
]
LABELS = ["fault_type", "fault_onset_time", "failure_time", "rul_hours"]


def load_config(path: str | Path = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def duty_cycle(n: int, marine: bool, rng: np.random.Generator) -> np.ndarray:
    """Piecewise-constant load segments (idle/partial/full) with small jitter, in [0, 1]."""
    probs = [0.15, 0.55, 0.30] if marine else [0.10, 0.40, 0.50]
    levels = [(0.05, 0.2), (0.35, 0.75), (0.8, 1.0)]
    load = np.empty(n)
    i = 0
    while i < n:  # loop over segments (hundreds), not rows
        dur = int(rng.integers(15, 180))
        lo, hi = levels[rng.choice(3, p=probs)]
        load[i : i + dur] = rng.uniform(lo, hi)
        i += dur
    return np.clip(load + rng.normal(0, 0.02, n), 0.0, 1.0)


def eta_curve(T: np.ndarray, eta_max: float) -> np.ndarray:
    """Catalyst NOx-conversion potential vs temperature: low <200 C, plateau 250-450 C, falls >500 C."""
    return eta_max * _sigmoid((T - 215.0) / 12.0) * (1.0 - _sigmoid((T - 530.0) / 25.0))


def simulate_engine(
    engine_id: str, hours: int, fault: str, marine: bool, cfg: dict, rng: np.random.Generator,
    start: pd.Timestamp,
) -> pd.DataFrame:
    ph, fc = cfg["physics"], cfg["faults"]
    n = hours * 60
    t = np.arange(n)
    ts = start + pd.to_timedelta(t, unit="min")

    # severity ramp 0 -> 1 between onset and failure (= last sample)
    if fault == "healthy":
        onset_idx, sev = None, np.zeros(n)
    else:
        onset_idx = int(n * rng.uniform(*fc["onset_frac"]))
        sev = np.clip((t - onset_idx) / (n - 1 - onset_idx), 0, 1) ** fc["severity_power"]

    def s(name: str) -> np.ndarray:
        return sev if fault == name else np.zeros(n)

    load = duty_cycle(n, marine, rng)
    rpm = (np.full(n, 1500.0) if not marine else 600 + 1200 * np.cbrt(load)) + rng.normal(0, 5, n)
    flow = 800 + 9000 * load + rng.normal(0, 50, n)

    # first-order thermal lag: y[k] = a*y[k-1] + (1-a)*u[k]
    a = np.exp(-1.0 / ph["temp_tau_min"])
    T_target = 170 + 330 * load
    T_base = lfilter([1 - a], [1, -a], T_target, zi=[a * T_target[0]])[0]

    # DPF soot: stateful (threshold-triggered regen) so it needs a time loop
    emit = (0.4 + 1.6 * load) * np.where(T_base < 300, 1.5, 1.0)  # g/min
    passive = 0.002 * np.clip(T_base - 380, 0, None) / 100        # fraction/min
    over = s("dpf_overload")
    soot = np.empty(n)
    regen = np.zeros(n, dtype=np.int8)
    x, left, cool = float(rng.uniform(100, 600)), 0, 0
    thr, dur = ph["soot_regen_threshold_g"], ph["regen_duration_min"]
    fail_draw = rng.random(n)
    for k in range(n):
        cool = max(cool - 1, 0)
        if left == 0 and cool == 0 and x > thr:
            if fail_draw[k] >= over[k]:
                left = dur
            else:  # overload: regen attempt fails with prob = severity; ECU retries after 2 h
                cool = 120
        burn = passive[k] * (1 - over[k])
        if left > 0:
            burn += 0.05
            regen[k] = 1
            left -= 1
        x = max(x + emit[k] - burn * x, 0.0)
        soot[k] = x
    # active regen (post-injection) lifts exhaust temp ~200 C, with the same thermal lag
    T = T_base + lfilter([1 - a], [1, -a], 200.0 * regen) + rng.normal(0, 3, n)

    nox_in = 300 + 900 * load + rng.normal(0, 15, n)
    dosing_on = T >= ph["dosing_min_temp_C"]
    cmd = np.where(dosing_on, ph["anr_target"] * nox_in * flow * 3.0e-3, 0.0)
    actual = cmd * (1 - 0.75 * s("injector_clog")) * (1 + rng.normal(0, 0.02, n))
    actual = np.clip(actual, 0, None)

    anr_act = np.where(cmd > 0, ph["anr_target"] * actual / np.maximum(cmd, 1e-9), 0.0)
    eta = np.minimum(eta_curve(T, ph["eta_max"]), 0.98 * anr_act)
    eta = np.where(dosing_on, eta, 0.03) * (1 - 0.6 * s("catalyst_aging"))
    nox_out = nox_in * (1 - eta)
    drift_sign = rng.choice([-1.0, 1.0])
    nox_out = nox_out + drift_sign * s("nox_sensor_drift") * (40 + 0.25 * nox_in)
    nox_out = np.clip(nox_out + rng.normal(0, 4, n), 0, None)

    crack = s("dpf_crack")
    dp = (flow / 1000) * (ph["dp_a"] * (1 - 0.4 * crack) + ph["dp_b"] * soot / 1000 * (1 - 0.85 * crack))
    dp = np.clip(dp + rng.normal(0, 0.15, n), 0, None)

    if onset_idx is None:
        onset_t, fail_t, rul = pd.NaT, pd.NaT, np.full(n, np.nan)
    else:
        onset_t, fail_t, rul = ts[onset_idx], ts[-1], (n - 1 - t) / 60.0

    f32 = np.float32
    return pd.DataFrame({
        "engine_id": engine_id, "timestamp": ts,
        "load_pct": (100 * load).astype(f32), "rpm": rpm.astype(f32), "exhaust_flow_kgph": flow.astype(f32),
        "T_scr_in_C": T.astype(f32), "NOx_in_ppm": nox_in.astype(f32),
        "def_dosing_cmd_mlph": cmd.astype(f32), "def_dosing_actual_mlph": actual.astype(f32),
        "NOx_out_ppm": nox_out.astype(f32), "dpf_soot_g": soot.astype(f32), "dpf_dp_kPa": dp.astype(f32),
        "regen_active": regen,
        "fault_type": fault, "fault_onset_time": onset_t, "failure_time": fail_t,
        "rul_hours": rul.astype(f32),
    })


def simulate_fleet(cfg: dict, n_engines: int | None = None, hours: tuple[int, int] | None = None,
                   seed: int | None = None) -> pd.DataFrame:
    """Simulate a fleet; fault classes are cycled so every class is present when n_engines >= 6."""
    fl = cfg["fleet"]
    n_engines = n_engines or fl["n_engines"]
    h_lo, h_hi = hours or (fl["hours_min"], fl["hours_max"])
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    classes = cfg["faults"]["classes"]
    faults = [classes[i % len(classes)] for i in range(n_engines)]
    rng.shuffle(faults)
    frames = []
    for i, fault in enumerate(faults):
        start = pd.Timestamp(fl["start"]) + pd.Timedelta(days=int(rng.integers(0, 30)))
        frames.append(simulate_engine(
            f"E{i + 1:03d}", int(rng.integers(h_lo, h_hi + 1)), fault,
            bool(rng.random() < fl["marine_fraction"]), cfg, rng, start,
        ))
    df = pd.concat(frames, ignore_index=True)
    df["engine_id"] = df["engine_id"].astype("category")
    df["fault_type"] = df["fault_type"].astype("category")
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="data/fleet.parquet")
    p.add_argument("--sample", action="store_true", help="small fleet for bundling with the app")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.sample:
        sc = cfg["sample"]
        df = simulate_fleet(cfg, sc["n_engines"], (sc["hours_min"], sc["hours_max"]), seed=cfg["seed"] + 1)
    else:
        df = simulate_fleet(cfg)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, compression="zstd", index=False, row_group_size=20_000)  # app reads per group
    print(f"wrote {len(df):,} rows, {df.engine_id.nunique()} engines -> {args.out}")


if __name__ == "__main__":
    main()

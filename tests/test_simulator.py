import numpy as np
import pandas as pd
import pytest

from sim.simulator import FAULTS, LABELS, SIGNALS, load_config, simulate_fleet


@pytest.fixture(scope="module")
def fleet() -> pd.DataFrame:
    return simulate_fleet(load_config(), n_engines=6, hours=(150, 200), seed=1)


def test_columns_and_classes(fleet):
    assert set(SIGNALS + LABELS) <= set(fleet.columns)
    assert set(fleet.fault_type.unique()) == set(FAULTS) | {"healthy"}
    assert not fleet[SIGNALS].isna().any().any()


def test_physical_ranges(fleet):
    assert fleet.load_pct.between(0, 100).all()
    assert fleet.T_scr_in_C.between(100, 800).all()
    assert (fleet.NOx_in_ppm > 0).all() and (fleet.NOx_out_ppm >= 0).all()
    assert (fleet.def_dosing_actual_mlph >= 0).all() and (fleet.dpf_soot_g >= 0).all()
    assert (fleet.dpf_dp_kPa >= 0).all()
    healthy = fleet[fleet.fault_type == "healthy"]
    assert (healthy.NOx_out_ppm <= healthy.NOx_in_ppm + 20).all()  # catalyst never creates NOx


def test_healthy_conversion_in_window(fleet):
    h = fleet[(fleet.fault_type == "healthy") & fleet.T_scr_in_C.between(280, 430)]
    eta = 1 - h.NOx_out_ppm / h.NOx_in_ppm
    assert eta.median() > 0.85


def test_labels(fleet):
    for fault, g in fleet.groupby("fault_type", observed=True):
        if fault == "healthy":
            assert g.failure_time.isna().all() and g.rul_hours.isna().all()
            continue
        for _, e in g.groupby("engine_id", observed=True):
            assert e.fault_onset_time.iloc[0] < e.failure_time.iloc[0] == e.timestamp.iloc[-1]
            assert e.rul_hours.iloc[-1] == 0 and np.all(np.diff(e.rul_hours.to_numpy()) < 0)


def test_faults_degrade_signals(fleet):
    def early_late(fault, col):
        e = fleet[fleet.fault_type == fault]
        return e[col].iloc[: len(e) // 5].mean(), e[col].iloc[-len(e) // 20 :].mean()

    e0, e1 = early_late("injector_clog", "def_dosing_actual_mlph")
    c0, c1 = early_late("injector_clog", "def_dosing_cmd_mlph")
    assert e1 / c1 < 0.5 < e0 / c0
    thr = load_config()["physics"]["soot_regen_threshold_g"]
    over = fleet[fleet.fault_type == "dpf_overload"].dpf_soot_g
    assert over.iloc[-len(over) // 10 :].max() > 1.2 * thr  # regen keeps failing
    assert fleet[fleet.fault_type == "healthy"].dpf_soot_g.max() < 1.15 * thr


def test_reproducible():
    cfg = load_config()
    a = simulate_fleet(cfg, n_engines=2, hours=(10, 12), seed=7)
    b = simulate_fleet(cfg, n_engines=2, hours=(10, 12), seed=7)
    pd.testing.assert_frame_equal(a, b)

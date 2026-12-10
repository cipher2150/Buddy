import numpy as np
import pandas as pd
import pytest

from core.features import build_features, feature_columns, group_starts, nox_efficiency, rolling_stats
from sim.simulator import load_config, simulate_fleet


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return simulate_fleet(load_config(), n_engines=3, hours=(30, 40), seed=3)


def test_nox_efficiency_guards():
    eta = nox_efficiency(np.array([0.0, 10, 500, 500]), np.array([0, 5, 50, 50]), np.array([300, 300, 300, 150]))
    assert np.isnan(eta[[0, 1, 3]]).all() and eta[2] == pytest.approx(0.9)


def test_rolling_stats_match_reference():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200).cumsum()
    y[[5, 50, 51]] = np.nan
    gs = group_starts(np.repeat(["a", "b"], 100))
    mean, std, slope = rolling_stats(y, 10, gs)
    for i in [20, 55, 99, 109, 150]:
        lo = max(i - 9, gs[i])
        win, t = y[lo : i + 1], np.arange(lo, i + 1)
        ok = ~np.isnan(win)
        assert mean[i] == pytest.approx(win[ok].mean())
        assert std[i] == pytest.approx(win[ok].std(ddof=1))
        assert slope[i] == pytest.approx(np.polyfit(t[ok], win[ok], 1)[0] * 60)
    assert np.isnan(std[100])  # first row of engine b: window does not reach back into engine a


def test_build_features_shape_and_no_nan(raw):
    f = build_features(raw)
    assert len(f) == len(raw)
    cols = feature_columns(f)
    assert len(cols) >= 50 and not f[cols].isna().any().any()
    assert np.isfinite(f[cols].to_numpy()).all()


def test_regen_counts_reset_per_engine(raw):
    f = build_features(raw)
    first = f.groupby("engine_id", observed=True).regen_count_total.first()
    assert (first <= 1).all()
    assert (f.groupby("engine_id", observed=True).regen_count_total.diff().dropna() >= 0).all()

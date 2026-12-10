import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from common import validate  # noqa: E402

from sim.simulator import load_config, simulate_fleet  # noqa: E402


@pytest.fixture(scope="module")
def good() -> pd.DataFrame:
    df = simulate_fleet(load_config(), n_engines=2, hours=(26, 28), seed=5)
    df["timestamp"] = df.timestamp.astype(str)  # as it arrives from CSV
    return df


def test_valid_passes(good):
    clean, errors, _ = validate(good)
    assert not errors and len(clean) == len(good)
    assert pd.api.types.is_datetime64_any_dtype(clean.timestamp)


def test_missing_column(good):
    _, errors, _ = validate(good.drop(columns=["NOx_out_ppm"]))
    assert errors and "NOx_out_ppm" in errors[0]


def test_non_numeric_and_bad_timestamp(good):
    bad = good.copy()
    bad["load_pct"] = bad.load_pct.astype(object)
    bad.loc[3, "load_pct"] = "abc"
    bad.loc[5, "timestamp"] = "not a date"
    _, errors, _ = validate(bad)
    assert any("load_pct" in e for e in errors) and any("timestamps" in e for e in errors)


def test_wrong_sampling(good):
    _, errors, _ = validate(good.iloc[::5])
    assert any("1 minute" in e for e in errors)


def test_short_engine_dropped(good):
    short = good[good.engine_id == good.engine_id.iloc[0]].head(100).assign(engine_id="SHORT")
    clean, errors, warnings = validate(pd.concat([good, short]))
    assert not errors and "SHORT" not in set(clean.engine_id) and any("Dropped" in w for w in warnings)


def test_gaps_filled(good):
    g = good.copy()
    g.loc[10:20, "T_scr_in_C"] = None
    clean, errors, warnings = validate(g)
    assert not errors and not clean.T_scr_in_C.isna().any() and warnings


@pytest.mark.skipif(not (ROOT / "models" / "models.joblib").exists(), reason="models not trained")
@pytest.mark.parametrize("page", ["Home.py", "pages/1_Analyze_data.py", "pages/2_Fault_diagnosis.py",
                                  "pages/3_RUL.py", "pages/4_Model_card.py"])
def test_pages_run(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / page), default_timeout=120).run()
    assert not at.exception, at.exception

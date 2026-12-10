"""Write matlab/sample_small.csv (inputs) and matlab/python_reference.csv (Python outputs)."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.features import group_starts, nox_efficiency, rolling_stats  # noqa: E402

df = pd.read_parquet(ROOT / "data" / "sample.parquet")
e = df[df.engine_id == df.engine_id.iloc[0]].head(3000)  # starts cold: includes NaN (low-temp) periods
inp = e[["NOx_in_ppm", "NOx_out_ppm", "T_scr_in_C"]].astype("float64")
inp.to_csv(ROOT / "matlab" / "sample_small.csv", index=False, float_format="%.9g")
inp = pd.read_csv(ROOT / "matlab" / "sample_small.csv")  # use exactly what MATLAB will read
eta = nox_efficiency(inp.NOx_in_ppm.to_numpy(), inp.NOx_out_ppm.to_numpy(), inp.T_scr_in_C.to_numpy())
m, s, sl = rolling_stats(eta, 60, group_starts(pd.Series(["e"] * len(eta)).to_numpy()))
pd.DataFrame({"eta": eta, "eta_mean_1h": m, "eta_std_1h": s, "eta_slope_1h": sl}).to_csv(
    ROOT / "matlab" / "python_reference.csv", index=False, float_format="%.17g", na_rep="NaN")
print(f"wrote {len(inp)} rows; NaN eta rows: {int(pd.isna(eta).sum())}")

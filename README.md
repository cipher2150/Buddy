# AfterTreatment Health Monitor

Condition monitoring and failure analysis for the emission aftertreatment system (**SCR + DPF**) of
high-power diesel engines (marine propulsion / gensets). A Streamlit app computes NOx conversion
efficiency, detects anomalies, classifies the fault type and estimates Remaining Useful Life (RUL).

> **Live demo:** `https://<your-service>.onrender.com` _(placeholder)_
> The free Render tier sleeps after 15 min idle — **the first load takes about 50 s**.

![demo](docs/demo.png) <!-- placeholder: record a GIF of the app -->

> ⚠️ All data is **simulated** by a physics-inspired model. No real engine or OEM data is used.

## Domain background

| Term | What it is |
|---|---|
| **SCR** (Selective Catalytic Reduction) | Catalyst that reduces NOx to N₂ + H₂O using ammonia. Efficiency η = 1 − NOx_out/NOx_in is high only in a temperature window (~250–450 °C), low below light-off (~200 °C), and falls above ~500 °C. |
| **DEF / AdBlue** | 32.5 % aqueous urea, dosed into the exhaust and decomposed into NH₃. Dosing follows the ammonia-to-NOx ratio (ANR). |
| **DPF** (Diesel Particulate Filter) | Wall-flow filter trapping soot; back-pressure ΔP rises with soot load until passive/active **regeneration** burns it off. |
| **EU Stage V / EPA Tier 4** | Emission limits for non-road / marine / genset engines that, in practice, require SCR (NOx) and often a DPF (particle number/mass). Aftertreatment failures put compliance — and uptime — at risk. |

Fault modes simulated and diagnosed: **catalyst aging, DEF injector clog, NOx sensor drift, DPF overload
(failed regeneration), DPF crack**.

## Architecture

```mermaid
flowchart LR
    C[config.yaml] --> S[sim/simulator.py<br/>physics-based fleet + fault injection]
    S -->|1-min time series + labels| F[core/features.py<br/>η, dosing ratio, ΔP residual,<br/>rolling mean/std/slope 1/6/24 h]
    F --> T[scripts/train.py<br/>GroupKFold by engine]
    T -->|models.joblib < 4 MB| M[(models/)]
    T --> J[(metrics.json)]
    D[(data/sample.parquet<br/>or uploaded CSV)] --> A
    M --> A[app/ Streamlit<br/>Overview · Analyze · Diagnosis · RUL · Model card]
    J --> A
    F --> A
    F -.parity.- ML[matlab/*.m<br/>Octave-compatible]
```

Models (scikit-learn only, no GPU):
- **Anomaly detection:** IsolationForest on healthy engines + robust z-score (median/MAD) of key health
  indicators; an alarm needs ≥ 50 % anomalous samples in the last 6 h (debounce).
- **Fault classification:** HistGradientBoostingClassifier, 6 classes (incl. healthy).
- **RUL:** three HistGradientBoostingRegressors with quantile loss (P10/P50/P90); the band is calibrated with
  **Mondrian** conformalized quantile regression (one CQR margin per predicted fault type) to 80 % coverage.

## Results

From [`models/metrics.json`](models/metrics.json): 30 simulated engines, 25,674 windows, **GroupKFold(5) by
engine** (no engine appears in both train and test).

| Metric | Value |
|---|---|
| Fault classification F1 (macro, 6 classes) | **0.819** |
| Per-class F1 | healthy 0.88 · catalyst_aging 0.80 · injector_clog 0.98 · nox_sensor_drift 0.75 · dpf_overload 0.54 · dpf_crack 0.97 |
| RUL MAE / RMSE (rows within 200 h of failure) | **30.6 h / 42.9 h** |
| RUL 80 % band coverage, held-out engines | **78.9 %** with Mondrian CQR (raw quantile band: 47.8 %); mean width 108 h |
| RUL coverage per true fault type | Mondrian **72–86 %** vs one global margin 60–95 % |
| Anomaly false-alarm rate on unseen healthy engines | **0.52 %** of time |
| Faulty engines detected | **22 / 25** (4 also alarmed before fault onset) |
| Detection lead time (first post-onset alarm → failure) | median **164 h**, min 24.5 h |
| Lead time by fault (median) | catalyst 163 h · injector 218 h · DPF crack 166 h · NOx sensor 95 h · DPF overload 49 h |

Top drivers (permutation importance): 24 h mean η, 24 h ΔP residual, 24 h η std, 24 h soot std, 1 h η.

**Footprint:** peak app memory **311 MB** (measured: `streamlit run` serving all 5 pages on the sample
data, macOS RSS), models 3.8 MB, sample data 9.2 MB.

## Run locally

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app/Home.py                 # uses committed models + sample data

# optional: regenerate everything
python -m sim.simulator --sample --out data/sample.parquet
python scripts/train.py                   # ~5 min on a laptop, rewrites models/
pytest -q && ruff check .
```

Upload schema (1-minute sampling, ≥ 24 h per engine):
`engine_id, timestamp, load_pct, rpm, exhaust_flow_kgph, T_scr_in_C, NOx_in_ppm, def_dosing_cmd_mlph,
def_dosing_actual_mlph, NOx_out_ppm, dpf_soot_g, dpf_dp_kPa, regen_active`. Use **Download sample CSV**
in the app for an example.

## Deploy on Render (free)

1. Push this repo to GitHub.
2. Render dashboard → **New → Blueprint** → select the repo. `render.yaml` defines a free Python web
   service (`pip install -r requirements.txt`, then `streamlit run app/Home.py --server.port $PORT ...`).
3. Wait for the build (~3–5 min). The app starts from the committed models — no training at startup.
4. Free-tier notes: 512 MB RAM (the app peaks around 311 MB), no persistent disk, sleeps after idle
   (**first request ~50 s**). `OMP_NUM_THREADS=1` and the system Arrow allocator are set in `render.yaml`
   to keep memory low.

## MATLAB / Octave parity

`matlab/nox_efficiency.m` and `matlab/rolling_slope.m` reproduce `core.features.nox_efficiency` and
`core.features.rolling_stats` (same prefix-sum algorithm, same NaN rules). `matlab/make_parity_data.py`
writes `sample_small.csv` (3,000 rows of one engine) and the Python outputs in `python_reference.csv`;
`check_parity.m` asserts a maximum absolute difference < 1e-9 for η and the 1 h mean, std and slope:

```bash
python matlab/make_parity_data.py
cd matlab && octave --no-gui --eval check_parity   # prints max |diff| per output, then PARITY OK
```

The `matlab-parity` job in GitHub Actions runs this check with Octave on every push.

## Project layout

```
sim/simulator.py      physics-based fleet simulator with fault injection
core/features.py      vectorized features (complexity documented per function)
core/models.py        labels, anomaly scoring, alarm logic, inference
scripts/train.py      training + GroupKFold evaluation -> models/
app/                  Streamlit multipage app
matlab/               Octave-compatible parity implementation
tests/                pytest: simulator, features, validation, page smoke tests
```

## Limitations

- Simulated data; one gradual fault per engine. Real ECU data has sensor dropouts, combined faults,
  and operating regimes not modelled here.
- Rows before fault onset are labelled healthy, so early DPF overload is often classified healthy.
- The RUL band uses Mondrian CQR by *predicted* fault (margins from +4 h for injector clog to +52 h when
  the classifier says healthy). Coverage holds on average over rows near failure, assuming new engines
  resemble the training fleet; it is not a per-engine guarantee. With about 5 engines per fault type,
  per-category coverage is noisy (72–86 %).

## Future work

- Validate on **real ECU / CAN (J1939) data** from a fleet; transfer learning from simulation.
- **LSTM autoencoder** for multivariate anomaly detection (would require a larger runtime than the free tier).
- **Edge deployment** on the engine controller or gateway (ONNX export of the tree models, MQTT alarms).
- Locally adaptive conformal intervals (e.g. normalized by RUL horizon) and survival models.

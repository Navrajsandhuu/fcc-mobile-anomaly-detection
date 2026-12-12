# FCC Mobile Broadband - Injected-Anomaly Detection Benchmark

Implements the *Models* sheet: 6 injected anomaly types x 3 severities (Low / Medium / High KPI
percentages) x 5 detectors (Dynamic Thresholds, Robust Z-score, STL + Robust z, Forecast
Residuals, Change Point) plus a Robust Z + Change Point hybrid, scored with Affiliation-Based F1, AUC-PR, Range-Based F1,
Composite F1 and Runtime / Cost, on real FCC Measuring Broadband America **mobile** data.

## Pipeline

```bash
pip install pandas numpy scipy statsmodels scikit-learn ruptures openpyxl
# 1. raw data (from data.fcc.gov/download/measuring-mobile-broadband-performance/data/)
mkdir -p data/raw && cd data/raw
curl -O https://data.fcc.gov/download/measuring-mobile-broadband-performance/data/fcc_mba_mobile_data-2022.zip
unzip fcc_mba_mobile_data-2022.zip && cd ../../src
python3 build_series.py                 # -> data/series_hourly.csv (hourly KPIs, 4 groups)
python3 run_experiment.py --dbu-per-hour 1.0   # -> results/per_run_results.csv
# (add a method later without re-running the rest: --methods "Robust Z + Change Point")
python3 build_report.py 1.0             # -> results/FCC_Mobile_Anomaly_Detection_Results.xlsx
```

| File | Purpose |
|---|---|
| `src/load_fcc.py` | Reads download / upload / latency CSVs (successful tests only) |
| `src/build_series.py` | Hourly DL_THP, UL_THP (median Mbps), Latency, Jitter (median ms), PacketLoss (pooled %) |
| `src/inject.py` | Severity table + the 6 anomaly shapes |
| `src/detectors.py` | The 5 detectors (common `score` interface) |
| `src/metrics.py` | Affiliation F1, AUC-PR, Range-based F1, Composite F1, cost |
| `src/run_experiment.py` | Calibration + evaluation loop (multiprocessing) |
| `src/build_report.py` | Excel table in the sheet's layout + breakdown sheets + `RESULTS.md` |

See the *Methodology* sheet of the workbook for the full protocol and assumptions.

## Notes / assumptions
* **TTFB** is not collected by the FCC MBA mobile app, so it cannot be evaluated on this dataset.
* Injection is relative to the expected level (hour-of-day mean of the history window):
  `x' = x + s * w_t * b_t`, which equals `x * (1 + s)` when `x ~ b_t` and still works for packet
  loss (often 0 in an hour).
* Thresholds are calibrated without labels: 99th percentile of each method's scores on clean
  windows of the same series (1 % false-alarm budget). AUC-PR is threshold-free.
* Cost uses `0.804 CAD x DBU/h x seconds / 3600`; DBU/h depends on your Databricks cluster
  (default 1.0 - change with `--dbu-per-hour`).

Headline numbers: see [RESULTS.md](RESULTS.md).

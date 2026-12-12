"""Benchmark: inject anomalies into FCC MBA mobile hourly KPI series and evaluate detectors.

Protocol
  * 20 real series = 4 groups (National, T-Mobile, Verizon, AT&T) x 5 KPIs
    (DL_THP, UL_THP, Latency, Jitter, PacketLoss), hourly, Jan-Nov 2022.
  * Each scenario uses a 28-day history window (fitting) + 14-day test window (scored).
  * Threshold calibration (unsupervised): per series & method, the alarm threshold is the
    99th percentile of the method's scores on N_CAL clean (un-injected) windows, i.e. a 1 %
    false-alarm budget. Calibration windows are drawn separately from evaluation windows.
  * Evaluation: N_EVAL random windows per series x 6 anomaly types x 3 severities.
  * Metrics per run: Affiliation F1, AUC-PR, Range-based F1, Composite F1, runtime, cost.
"""
import argparse, os, time, warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd

from inject import inject, ANOMALY_TYPES, SEVERITIES, DIRECTION
from functools import partial
from detectors import DETECTORS, HYBRIDS, make_hybrid, cusum, calibrate_cusum
from metrics import evaluate, cost_cad

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "series_hourly.csv")
OUT = os.path.join(HERE, "..", "results")
KPIS = ["DL_THP", "UL_THP", "Latency", "Jitter", "PacketLoss"]
N_TRAIN, N_TEST = 28 * 24, 14 * 24
CAL_Q = 0.99


def windows(n, k, rng):
    return rng.integers(0, n - N_TRAIN - N_TEST, size=k)


def run_series(args):
    group, kpi, x, hours, n_cal, n_eval, seed, dbu, methods = args
    warnings.filterwarnings("ignore")
    d = DIRECTION[kpi]
    rng = np.random.default_rng(seed)
    cal_w, eval_w = windows(len(x), n_cal, rng), windows(len(x), n_eval, rng)

    # ---- threshold calibration on clean windows
    def cal_slices():
        for w in cal_w:
            yield (x[w:w + N_TRAIN], x[w + N_TRAIN:w + N_TRAIN + N_TEST],
                   hours[w:w + N_TRAIN], hours[w + N_TRAIN:w + N_TRAIN + N_TEST])

    thr = {}
    for m, f in DETECTORS.items():
        if m == "CUSUM":
            continue
        sc = [f(tr, te, d, htr, hte)[0] for tr, te, htr, hte in cal_slices()]
        thr[m] = float(np.quantile(np.concatenate(sc), CAL_Q))
    fns = dict(DETECTORS)
    # CUSUM: decision interval h (restart after alarm) tuned to the same 1 % alarm rate
    thr["CUSUM"] = calibrate_cusum(list(cal_slices()), d, rate=1 - CAL_Q)
    fns["CUSUM"] = partial(cusum, h=thr["CUSUM"])
    # hybrids: components scaled by their own thresholds, then re-calibrated to 1 %
    for h in HYBRIDS:
        fns[h] = make_hybrid(h, thr, fns)
        sc = [fns[h](tr, te, d, htr, hte)[0] for tr, te, htr, hte in cal_slices()]
        thr[h] = float(np.quantile(np.concatenate(sc), CAL_Q))
    fns = {m: f for m, f in fns.items() if methods is None or m in methods}

    # ---- evaluation
    rows = []
    for wi, w in enumerate(eval_w):
        tr, te = x[w:w + N_TRAIN], x[w + N_TRAIN:w + N_TRAIN + N_TEST]
        htr, hte = hours[w:w + N_TRAIN], hours[w + N_TRAIN:w + N_TRAIN + N_TEST]
        for ti, kind in enumerate(ANOMALY_TYPES):
            for si, sev in enumerate(SEVERITIES):
                # same anomaly placement for every severity -> severity is the only change
                r = np.random.default_rng([seed, wi, ti])
                xi, lab = inject(te, hte, tr, htr, kpi, kind, sev, r)
                for m, f in fns.items():
                    t0 = time.perf_counter()
                    score, _ = f(tr, xi, d, htr, hte)
                    pred = score > thr[m]
                    dt = time.perf_counter() - t0
                    res = evaluate(lab, score, pred)
                    res.update(group=group, kpi=kpi, window=wi, anomaly=kind, severity=sev,
                               method=m, threshold=thr[m], runtime_s=dt,
                               cost_cad=cost_cad(dt, dbu), n_points=len(xi),
                               anomaly_frac=lab.mean())
                    rows.append(res)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cal", type=int, default=5)
    ap.add_argument("--n-eval", type=int, default=10)
    ap.add_argument("--dbu-per-hour", type=float, default=1.0,
                    help="DBU consumption rate of the cluster (Databricks); cost = 0.804 CAD x DBU/h x s / 3600")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--methods", nargs="+", default=None,
                    help="only run these methods and merge them into the existing results file")
    a = ap.parse_args()

    s = pd.read_csv(DATA, parse_dates=["ts"])
    jobs = []
    for gi, (g, df) in enumerate(s.groupby("group", sort=True)):
        df = df.sort_values("ts")
        hours = df.ts.dt.hour.values
        for ki, k in enumerate(KPIS):
            x = df[k].interpolate(limit_direction="both").values.astype(float)
            jobs.append((g, k, x, hours, a.n_cal, a.n_eval, a.seed * 100 + gi * 10 + ki, a.dbu_per_hour, a.methods))
    t0 = time.time()
    with Pool(a.procs) as p:
        out = p.map(run_series, jobs)
    df = pd.DataFrame([r for rows in out for r in rows])
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "per_run_results.csv")
    if a.methods and os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old[~old.method.isin(a.methods)], df], ignore_index=True)
    df.to_csv(path, index=False)
    print(f"{len(df)} detector runs in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

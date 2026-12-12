"""Five anomaly detectors: 2 baselines + 3 statistical methods.

Common interface: detector(train, test, direction, hours_train, hours_test) -> (score, pred)
  train/test : 1-D float arrays (history used for fitting, window being scored)
  direction  : +1 if higher values are degradations (latency...), -1 if lower (throughput)
  score      : continuous anomaly score for every test point (higher = more anomalous)
  pred       : boolean prediction from the method's default threshold (fixed a priori,
               not tuned on the injected labels)
All scores are one-sided in the KPI's degradation direction.
"""
import numpy as np
import ruptures as rpt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL

MAD_K = 1.4826  # MAD -> sigma for Gaussian data


def _mad(x):
    m = np.nanmedian(x)
    mad = MAD_K * np.nanmedian(np.abs(x - m))
    return m, (mad if mad > 0 else np.nanstd(x) or 1.0)


# ---------------------------------------------------------------- Baseline 1
def dynamic_threshold(train, test, direction, h_tr=None, h_te=None, window=168, k=3.0):
    """Trailing rolling mean +/- k*std band over the previous `window` hours (1 week)."""
    x = np.concatenate([train, test])
    n0 = len(train)
    c = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])
    i = np.arange(n0, len(x))
    s1 = c[i] - c[i - window]
    s2 = c2[i] - c2[i - window]
    mu = s1 / window
    sd = np.sqrt(np.maximum(s2 / window - mu ** 2, 1e-12))
    score = direction * (test - mu) / sd
    return score, score > k


# ---------------------------------------------------------------- Baseline 2
def robust_zscore(train, test, direction, h_tr=None, h_te=None, k=3.5):
    """Global robust z-score: median / MAD of the training window."""
    m, s = _mad(train)
    score = direction * (test - m) / s
    return score, score > k


# ---------------------------------------------------------------- Statistical 1
def stl_robust_z(train, test, direction, h_tr=None, h_te=None, period=24, k=3.5):
    """Robust STL decomposition (daily period) + robust z-score of the remainder."""
    x = np.concatenate([train, test])
    res = STL(x, period=period, robust=True).fit()
    r = res.resid
    m, s = _mad(r[:len(train)])
    score = direction * (r[len(train):] - m) / s
    return score, score > k


# ---------------------------------------------------------------- Statistical 2
def forecast_residuals(train, test, direction, h_tr=None, h_te=None, period=24, k=3.5):
    """Holt-Winters (additive level + daily seasonality) fitted on history, then
    one-step-ahead forecasts through the test window; robust z of forecast residuals."""
    fit = ExponentialSmoothing(train, trend=None, seasonal="add",
                               seasonal_periods=period,
                               initialization_method="estimated").fit()
    a = fit.params["smoothing_level"]
    g = fit.params["smoothing_seasonal"]
    lvl = fit.params["initial_level"]
    sea = np.array(fit.params["initial_seasons"], dtype=float).copy()
    x = np.concatenate([train, test])
    resid = np.empty(len(x))
    for t, y in enumerate(x):
        j = t % period
        f = lvl + sea[j]
        resid[t] = y - f
        new_l = a * (y - sea[j]) + (1 - a) * lvl
        sea[j] = g * (y - lvl) + (1 - g) * sea[j]
        lvl = new_l
    m, s = _mad(resid[period:len(train)])
    score = direction * (resid[len(train):] - m) / s
    return score, score > k


# ---------------------------------------------------------------- Statistical 3
def change_point(train, test, direction, h_tr, h_te, k=2.5, pen_mult=3.0):
    """PELT change-point segmentation (L2 cost) of the de-seasonalised, robust-scaled
    test window. Each point is scored by the robust z of its segment's mean level."""
    prof = np.array([np.nanmedian(train[h_tr == h]) for h in range(24)])
    r_tr = train - prof[h_tr]
    m, s = _mad(r_tr)
    z = (test - prof[h_te] - m) / s
    z_clip = np.clip(z, -10, 10)
    algo = rpt.Pelt(model="l2", min_size=2, jump=1).fit(z_clip.reshape(-1, 1))
    bkps = algo.predict(pen=pen_mult * np.log(len(z)))
    score = np.empty(len(z))
    st = 0
    for b in bkps:
        score[st:b] = direction * z_clip[st:b].mean()
        st = b
    return score, score > k


DETECTORS = {
    "Dynamic Thresholds": dynamic_threshold,
    "Robust Z-score": robust_zscore,
    "STL+ Robust z": stl_robust_z,
    "Forecast Residuals": forecast_residuals,
    "Change Point": change_point,
}
GROUP = {"Dynamic Thresholds": "Baseline", "Robust Z-score": "Baseline",
         "STL+ Robust z": "Statistical Methods", "Forecast Residuals": "Statistical Methods",
         "Change Point": "Statistical Methods"}


# ---------------------------------------------------------------- Statistical 4
def _cusum_z(train, test, direction, h_tr, h_te, z_clip=5.0):
    prof = np.array([np.nanmedian(train[h_tr == h]) for h in range(24)])
    m, s = _mad(train - prof[h_tr])
    return np.clip(direction * (test - prof[h_te] - m) / s, -z_clip, z_clip)


def _cusum_stat(z, k_ref, h):
    S = np.empty(len(z))
    acc = 0.0
    for t, v in enumerate(z):
        acc = max(0.0, acc + v - k_ref)
        S[t] = acc
        if acc > h:          # alarm -> restart (textbook tabular CUSUM)
            acc = 0.0
    return S


def cusum(train, test, direction, h_tr, h_te, h=np.inf, k_ref=0.5):
    """Textbook one-sided tabular CUSUM on de-seasonalised robust z:
        z_t = clip((x_t - hour-of-day median_history - median) / (1.4826 * MAD), +/-5)
        S_t = max(0, S_(t-1) + direction * z_t - k_ref);  alarm when S_t > h, then S restarts at 0.
    k_ref = 0.5 targets persistent shifts of ~1 robust sigma. The decision interval h is
    calibrated on clean windows (calibrate_cusum) so alarms fire on 1 % of clean hours,
    the same false-alarm budget as the other methods. Score = S_t (value before any restart)."""
    S = _cusum_stat(_cusum_z(train, test, direction, h_tr, h_te), k_ref, h)
    return S, S > h


def calibrate_cusum(slices, direction, rate=0.01, k_ref=0.5):
    """Bisection on h so that the alarm rate on clean windows equals `rate`."""
    zs = [_cusum_z(tr, te, direction, htr, hte) for tr, te, htr, hte in slices]
    lo, hi = 0.0, 500.0
    for _ in range(40):
        h = (lo + hi) / 2
        r = np.mean(np.concatenate([_cusum_stat(z, k_ref, h) > h for z in zs]))
        lo, hi = (h, hi) if r > rate else (lo, h)
    return hi


DETECTORS["CUSUM"] = cusum
GROUP["CUSUM"] = "Statistical Methods"


# ---------------------------------------------------------------- Hybrids
# name -> (spike component, persistent-shift component)
HYBRIDS = {
    "Robust Z + Change Point": ("Robust Z-score", "Change Point"),
    "Robust Z + CUSUM": ("Robust Z-score", "CUSUM"),
}
HYBRID = "Robust Z + Change Point"   # kept for backward compatibility


def make_hybrid(name, thr, fns=None):
    """Hybrid of two detectors: each component score is divided by its own calibrated
    threshold and the hybrid score is the larger of the two, so it alarms when either
    component would. The hybrid's own threshold is then re-calibrated to the same 1 %
    false-alarm budget as every other method."""
    a, b = HYBRIDS[name]
    fns = fns or DETECTORS
    fa, fb = fns[a], fns[b]
    ta, tb = max(thr[a], 1e-6), max(thr[b], 1e-6)

    def f(train, test, direction, h_tr, h_te):
        sa, _ = fa(train, test, direction, h_tr, h_te)
        sb, _ = fb(train, test, direction, h_tr, h_te)
        score = np.maximum(sa / ta, sb / tb)
        return score, score > 1.0
    return f


def robust_z_change_point(train, test, direction, h_tr, h_te, thr_rz, thr_cp):
    """Backward-compatible wrapper for the Robust Z + Change Point hybrid."""
    return make_hybrid(HYBRID, {"Robust Z-score": thr_rz, "Change Point": thr_cp})(
        train, test, direction, h_tr, h_te)


for _h in HYBRIDS:
    GROUP[_h] = "Hybrid"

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


# ---------------------------------------------------------------- Hybrid
HYBRID = "Robust Z + Change Point"


def robust_z_change_point(train, test, direction, h_tr, h_te, thr_rz, thr_cp):
    """Hybrid: Robust Z-score (spikes) OR PELT change point (persistent shifts).
    Each component score is divided by its own calibrated threshold, and the hybrid score
    is the larger of the two, so the hybrid alarms when either component would.
    The hybrid's final threshold is re-calibrated to the same 1 % false-alarm budget."""
    s_rz, _ = robust_zscore(train, test, direction)
    s_cp, _ = change_point(train, test, direction, h_tr, h_te)
    score = np.maximum(s_rz / max(thr_rz, 1e-6), s_cp / max(thr_cp, 1e-6))
    return score, score > 1.0


GROUP[HYBRID] = "Hybrid"

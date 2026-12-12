"""Synthetic anomaly injection following the 'Injected Anomalies' design sheet.

Every anomaly is written as   x'_t = x_t + s * w_t * b_t
  s   : signed KPI severity percentage (table below, e.g. DL_THP Low = -15%)
  w_t : anomaly shape in [0, 1] (depends on anomaly type)
  b_t : expected (normal) KPI level at time t = hour-of-day mean of the training window.
Using the expected level b_t, rather than the observed x_t, keeps "apply X% degradation"
meaningful for zero-inflated KPIs such as packet loss; for the other KPIs x_t ~ b_t, so it
is equivalent to x_t * (1 + s).
"""
import numpy as np

# KPI severity table from the "Models" sheet (signed: direction of degradation)
SEVERITY = {
    "DL_THP":     {"Low": -0.15, "Medium": -0.30, "High": -0.50},
    "UL_THP":     {"Low": -0.15, "Medium": -0.30, "High": -0.50},
    "TTFB":       {"Low": 0.20, "Medium": 0.50, "High": 1.00},   # not in FCC mobile data
    "PacketLoss": {"Low": 0.25, "Medium": 0.75, "High": 1.50},
    "Latency":    {"Low": 0.20, "Medium": 0.50, "High": 1.00},
    "Jitter":     {"Low": 0.25, "Medium": 0.75, "High": 1.50},
}
# +1: higher is worse, -1: lower is worse
DIRECTION = {k: (1 if v["High"] > 0 else -1) for k, v in SEVERITY.items()}

ANOMALY_TYPES = ["Point Anomaly", "Sustained Degradation", "Gradual Degradation",
                 "Level Shift", "Intermittent Anomaly", "Seasonal Anomaly"]
SEVERITIES = ["Low", "Medium", "High"]


def hod_profile(train, train_hours, stat=np.nanmean):
    """24-value hour-of-day profile of the training window."""
    return np.array([stat(train[train_hours == h]) for h in range(24)])


def _shape(kind, n, rng, test_hours, prof, direction):
    """Return (w, label) arrays of length n for one injected scenario."""
    w = np.zeros(n)
    lab = np.zeros(n, dtype=bool)
    if kind == "Point Anomaly":
        # 3 isolated single-hour spikes, at least 48 h apart
        while True:
            idx = np.sort(rng.choice(np.arange(12, n - 12), 3, replace=False))
            if np.all(np.diff(idx) >= 48):
                break
        w[idx] = 1
        lab[idx] = True
    elif kind == "Sustained Degradation":
        L = rng.integers(24, 73)                      # 1-3 days, constant
        a = rng.integers(24, n - L - 24)
        w[a:a + L] = 1
        lab[a:a + L] = True
    elif kind == "Gradual Degradation":
        R = rng.integers(72, 121)                     # 3-5 day linear ramp, then 24 h at target
        L = R + 24
        a = rng.integers(24, n - L - 24)
        w[a:a + R] = np.linspace(1 / R, 1, R)
        w[a + R:a + L] = 1
        lab[a:a + L] = True
    elif kind == "Level Shift":
        a = rng.integers(int(0.3 * n), int(0.6 * n))  # abrupt, persists to end of window
        w[a:] = 1
        lab[a:] = True
    elif kind == "Intermittent Anomaly":
        a = rng.integers(24, n - 96 - 24)             # 5 short bursts (1-3 h) within 4 days
        for k in range(5):
            st = a + 19 * k + rng.integers(0, 6)
            ln = rng.integers(1, 4)
            w[st:st + ln] = 1
            lab[st:st + ln] = True
    elif kind == "Seasonal Anomaly":
        # 48 h in which the KPI's normal daily pattern is exaggerated: the deviation
        # follows the busy-hour shape (largest where the KPI is normally worst),
        # i.e. a deviation from the weekly/daily expectation rather than a flat offset.
        dev = direction * (prof - np.nanmean(prof))
        shape = np.clip(dev, 0, None)
        shape = shape / shape.max() if shape.max() > 0 else np.ones(24)
        starts = [i for i in range(24, n - 72) if test_hours[i] == 0]
        a = rng.choice(starts)
        hw = shape[test_hours[a:a + 48]]
        w[a:a + 48] = hw
        lab[a:a + 48] = hw > 0.2
    else:
        raise ValueError(kind)
    return w, lab


def inject(test, test_hours, train, train_hours, kpi, kind, severity, rng):
    """Inject one anomaly scenario into a copy of `test`. Returns (x_injected, labels)."""
    prof = hod_profile(train, train_hours)
    base = prof[test_hours]
    s = SEVERITY[kpi][severity]
    w, lab = _shape(kind, len(test), rng, test_hours, prof, DIRECTION[kpi])
    x = test + s * w * base
    return np.clip(x, 0, None), lab

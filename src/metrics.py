"""Evaluation metrics from the 'Performance Metric' sheet.

Affiliation-Based F1 : Huet, Navarro & Rossi (KDD 2022) - precision/recall from temporal
                       distance between predicted and true events inside each event's
                       zone of affiliation (discrete-time implementation).
AUC-PR               : area under the point-wise precision-recall curve (average precision).
Range-Based F1       : Tatbul et al. (NeurIPS 2018); alpha=0, flat positional bias,
                       reciprocal cardinality factor.
Composite F1         : Garg et al. (2021); point-wise precision x event-wise recall.
Runtime / Cost       : wall-clock seconds; cost (CAD) = 0.804 * DBU/h * seconds / 3600.
"""
import numpy as np
from sklearn.metrics import average_precision_score

CAD_PER_DBU = 0.804


def ranges(b):
    """Contiguous True runs of a boolean array as inclusive (start, end) tuples."""
    b = np.asarray(b, dtype=bool).astype(int)
    d = np.diff(np.concatenate([[0], b, [0]]))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0] - 1
    return list(zip(starts, ends))


def _f1(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


# ------------------------------------------------------------ Affiliation F1
def affiliation_f1(label, pred):
    n = len(label)
    ev = ranges(label)
    if not ev:
        return np.nan, np.nan, np.nan
    pts = np.arange(n)
    # zones of affiliation: split at midpoints between consecutive events
    bounds = [0]
    for (a0, b0), (a1, b1) in zip(ev[:-1], ev[1:]):
        bounds.append(int(np.floor((b0 + a1) / 2)) + 1)
    bounds.append(n)
    precs, recs = [], []
    for j, (a, b) in enumerate(ev):
        lo, hi = bounds[j], bounds[j + 1]
        zone = pts[lo:hi]
        dist_ev = np.where(zone < a, a - zone, np.where(zone > b, zone - b, 0))
        p_idx = zone[pred[lo:hi]]
        if len(p_idx) == 0:
            recs.append(0.0)
            continue
        # precision: survival of each prediction's distance to the event, under a
        # uniformly random prediction in the zone
        d_p = np.where(p_idx < a, a - p_idx, np.where(p_idx > b, p_idx - b, 0))
        precs.append(np.mean([(dist_ev >= d).mean() for d in d_p]))
        # recall: for each true point, survival of its distance to the closest
        # prediction under a uniformly random point in the zone
        ev_pts = np.arange(a, b + 1)
        d_r = np.min(np.abs(ev_pts[:, None] - p_idx[None, :]), axis=1)
        dz = np.abs(ev_pts[:, None] - zone[None, :])
        recs.append(np.mean((dz >= d_r[:, None]).mean(axis=1)))
    P = float(np.mean(precs)) if precs else 0.0
    R = float(np.mean(recs))
    return _f1(P, R), P, R


# ------------------------------------------------------------ Range-based F1
def _card(k):
    return 1.0 if k <= 1 else 1.0 / k


def range_f1(label, pred, alpha=0.0):
    R_ = ranges(label)
    P_ = ranges(pred)
    if not R_:
        return np.nan, np.nan, np.nan
    if not P_:
        return 0.0, 0.0, 0.0

    def ov(x, y):
        return max(0, min(x[1], y[1]) - max(x[0], y[0]) + 1)

    rec = []
    for r in R_:
        o = [ov(r, p) for p in P_]
        k = sum(1 for v in o if v > 0)
        exist = 1.0 if k > 0 else 0.0
        overlap = _card(k) * sum(o) / (r[1] - r[0] + 1)
        rec.append(alpha * exist + (1 - alpha) * overlap)
    prec = []
    for p in P_:
        o = [ov(p, r) for r in R_]
        k = sum(1 for v in o if v > 0)
        prec.append(_card(k) * sum(o) / (p[1] - p[0] + 1))
    Pm, Rm = float(np.mean(prec)), float(np.mean(rec))
    return _f1(Pm, Rm), Pm, Rm


# ------------------------------------------------------------ Composite F1
def composite_f1(label, pred):
    tp = np.sum(label & pred)
    fp = np.sum(~label & pred)
    p_pw = tp / (tp + fp) if tp + fp else 0.0
    ev = ranges(label)
    if not ev:
        return np.nan, np.nan, np.nan
    r_ev = np.mean([pred[a:b + 1].any() for a, b in ev])
    return _f1(p_pw, r_ev), p_pw, r_ev


# ------------------------------------------------------------ AUC-PR
def auc_pr(label, score):
    s = np.nan_to_num(np.asarray(score, float), nan=-1e9, posinf=1e9, neginf=-1e9)
    return float(average_precision_score(label.astype(int), s))


def cost_cad(seconds, dbu_per_hour):
    return CAD_PER_DBU * dbu_per_hour * seconds / 3600.0


def evaluate(label, score, pred):
    label = np.asarray(label, bool)
    pred = np.asarray(pred, bool)
    aff, aff_p, aff_r = affiliation_f1(label, pred)
    rf, rp, rr = range_f1(label, pred)
    cf, cp, cr = composite_f1(label, pred)
    return {
        "Affiliation-Based F1": aff, "Aff_P": aff_p, "Aff_R": aff_r,
        "AUC-PR": auc_pr(label, score),
        "Range-Based F1": rf, "Range_P": rp, "Range_R": rr,
        "Composite F1": cf, "PW_Precision": cp, "Event_Recall": cr,
    }

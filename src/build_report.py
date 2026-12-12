"""Turn per-run results into the 'Injected Anomalies' results table (Excel) + summary CSVs."""
import os
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from inject import ANOMALY_TYPES, SEVERITIES, SEVERITY
from detectors import DETECTORS, GROUP, HYBRIDS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
METRICS = ["Affiliation-Based F1", "AUC-PR", "Range-Based F1", "Composite F1"]
DESC = {
    "Point Anomaly": "Sensitivity to isolated spikes",
    "Sustained Degradation": "Detection of persistent issues",
    "Gradual Degradation": "Detection of emerging problems",
    "Level Shift": "Detection of structural changes",
    "Intermittent Anomaly": "Detection of recurring instability",
    "Seasonal Anomaly": "Ability to distinguish seasonality from degradation",
}
METHODS = list(DETECTORS) + list(HYBRIDS)
GROUPS = ["Baseline", "Statistical Methods", "Hybrid"]
RED = PatternFill("solid", fgColor="E31B23")
GREY = PatternFill("solid", fgColor="EDEDED")
WHITE_B = Font(bold=True, color="FFFFFF")
THIN = Side(style="thin", color="808080")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


def hdr(ws, r, c, v, r2=None, c2=None):
    ws.cell(r, c, v)
    if r2 or c2:
        ws.merge_cells(start_row=r, start_column=c, end_row=r2 or r, end_column=c2 or c)
    for rr in range(r, (r2 or r) + 1):
        for cc in range(c, (c2 or c) + 1):
            cell = ws.cell(rr, cc)
            cell.fill, cell.font, cell.alignment, cell.border = RED, WHITE_B, CENTER, BOX


def main_table(ws, agg, n_runs):
    ws.title = "Injected Anomalies"
    ws["A1"] = "Injected Anomalies - FCC MBA Mobile (2022), mean over 4 groups x 5 KPIs x 10 windows"
    ws["A1"].font = Font(bold=True, size=14)
    r0 = 3
    hdr(ws, r0, 1, "Anomaly Type", r0 + 2)
    hdr(ws, r0, 2, "Description", r0 + 2)
    hdr(ws, r0, 3, "Performance Metrics", r0 + 2)
    col = 4
    for grp in GROUPS:
        ms = [m for m in METHODS if GROUP[m] == grp]
        hdr(ws, r0, col, grp, None, col + 3 * len(ms) - 1)
        for m in ms:
            hdr(ws, r0 + 1, col, m, None, col + 2)
            for i, s in enumerate(SEVERITIES):
                hdr(ws, r0 + 2, col + i, s)
            col += 3
    r = r0 + 3
    rows_metric = METRICS + ["Run Time / Costs"]
    for ti, t in enumerate(ANOMALY_TYPES):
        fill = GREY if ti % 2 == 0 else None
        ws.merge_cells(start_row=r, start_column=1, end_row=r + 4, end_column=1)
        ws.merge_cells(start_row=r, start_column=2, end_row=r + 4, end_column=2)
        ws.cell(r, 1, t)
        ws.cell(r, 2, DESC[t])
        for k, met in enumerate(rows_metric):
            ws.cell(r + k, 3, met if met != "Run Time / Costs" else "Run Time (ms)")
            col = 4
            for m in [m for g in GROUPS for m in METHODS if GROUP[m] == g]:
                for s in SEVERITIES:
                    row = agg.loc[(t, m, s)]
                    if met == "Run Time / Costs":
                        v = round(float(row['runtime_ms']), 3)  # numeric ms (cost: Method summary sheet)
                    else:
                        v = round(float(row[met]), 3)
                    ws.cell(r + k, col, v)
                    col += 1
        for rr in range(r, r + 5):
            for cc in range(1, col):
                c = ws.cell(rr, cc)
                c.border, c.alignment = BOX, CENTER
                if fill is not None and cc <= 3:
                    c.fill = fill
        r += 5
    last_col = 3 + 3 * len(METHODS)
    # colour scale for metric rows
    for ti in range(len(ANOMALY_TYPES)):
        rr = r0 + 3 + 5 * ti
        rng = f"D{rr}:{get_column_letter(last_col)}{rr + 3}"
        ws.conditional_formatting.add(rng, ColorScaleRule(start_type="num", start_value=0, start_color="F8696B",
                                                          mid_type="num", mid_value=0.5, mid_color="FFEB84",
                                                          end_type="num", end_value=1, end_color="63BE7B"))
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 24
    ws.column_dimensions["C"].width = 20
    for c in range(4, last_col + 1):
        ws.column_dimensions[get_column_letter(c)].width = 15
    ws.freeze_panes = "D6"
    ws.cell(r + 1, 1, f"Each value = mean over {n_runs} runs (series x windows). Run Time / Costs = mean wall-clock "
                      "ms per 14-day series (incl. fitting) / CAD per 1,000 detector runs "
                      "(0.804 CAD x DBU/h x s / 3600, DBU/h as set at run time). Colour: red 0 -> green 1.")
    ws.cell(r + 1, 1).font = Font(italic=True, size=9)


def df_sheet(wb, title, df, index=True, floatfmt="0.000"):
    ws = wb.create_sheet(title)
    df = df.reset_index() if index else df
    for j, c in enumerate(df.columns, 1):
        hdr(ws, 1, j, str(c))
        ws.column_dimensions[get_column_letter(j)].width = max(12, len(str(c)) + 2)
    for i, row in enumerate(df.itertuples(index=False), 2):
        for j, v in enumerate(row, 1):
            if isinstance(v, (float, np.floating)):
                v = None if np.isnan(v) else float(v)
            cell = ws.cell(i, j, v)
            if isinstance(v, float):
                cell.number_format = floatfmt
    ws.freeze_panes = "B2"
    return ws


def methodology(wb, dbu, n_runs, thr):
    ws = wb.create_sheet("Methodology")
    lines = [
        ("Data", "FCC Measuring Broadband America - Mobile raw data (data.fcc.gov/download/measuring-mobile-broadband-performance), "
                 "Jan-Nov 2022, ~400k cellular tests (download, upload, UDP latency)."),
        ("Series", "Hourly aggregates for National + T-Mobile, Verizon, AT&T (maxmind_isp): DL_THP & UL_THP = median Mbps; "
                   "Latency & Jitter = median ms; PacketLoss = pooled % lost of 200 UDP packets/test. 20 series x 8,016 h."),
        ("TTFB", "Not measured by the FCC MBA mobile app -> not evaluated (severity values kept in code for other datasets)."),
        ("Windows", "Each scenario: 28-day history (fit) + 14-day test window (scored). 10 random windows per series."),
        ("Injection", "x' = x + s * w_t * b_t ; s = KPI severity % (sheet table), b_t = hour-of-day mean of history "
                      "(expected level), w_t = anomaly shape. Degradation direction: throughput down, latency/jitter/loss up."),
        ("Point", "3 single-hour spikes >= 48 h apart (3 events)."),
        ("Sustained", "Constant degradation for 24-72 h."),
        ("Gradual", "Linear ramp 0 -> s over 72-120 h, then 24 h at s."),
        ("Level Shift", "Abrupt step at 30-60 % of the test window, persists to the end."),
        ("Intermittent", "5 bursts of 1-3 h within ~4 days (5 events)."),
        ("Seasonal", "48 h in which the daily busy-hour pattern is exaggerated: deviation follows the KPI's own "
                     "hour-of-day shape (max s at the normally-worst hour); labels where shape > 0.2."),
        ("Dynamic Thresholds", "Trailing 168 h rolling mean +/- k*std (score = one-sided z vs trailing week)."),
        ("Robust Z-score", "(x - median) / (1.4826 * MAD) of history; one-sided."),
        ("STL + Robust z", "Robust STL (period 24) on history+test; robust z of remainder vs history remainder."),
        ("Forecast Residuals", "Holt-Winters (additive level + daily seasonality) fitted on history; one-step-ahead "
                               "forecasts through test; robust z of residuals."),
        ("Change Point", "PELT (L2 cost, pen = 3 ln n) on de-seasonalised robust-scaled test window; each point "
                         "scored by its segment mean."),
        ("CUSUM", "Textbook one-sided tabular CUSUM on de-seasonalised robust z (hour-of-day median, history MAD); "
                  "k = 0.5, z clipped to +/-5, restart after each alarm; decision interval h found by bisection "
                  "so alarms fire on 1 % of clean hours; score = CUSUM statistic."),
        ("Robust Z + CUSUM", "Hybrid: max(robust z / its threshold, CUSUM / its threshold); alarms when either "
                             "fires; final threshold re-calibrated to the same 1 % false-alarm budget."),
        ("Robust Z + Change Point", "Hybrid: max(robust z / its threshold, change-point score / its threshold), i.e. "
                                    "alarms when either component fires; final threshold re-calibrated to the same 1 % "
                                    "false-alarm budget. Runtime = both components."),
        ("Thresholds", "Unsupervised: per series & method, 99th percentile of scores on 5 clean (un-injected) windows "
                       "(1 % false-alarm budget). No labels used. Mean thresholds per method: "
                       + "; ".join(f"{k} {v:.2f}" for k, v in thr.items())),
        ("Affiliation F1", "Huet et al. 2022 - distance-based precision/recall within each event's affiliation zone."),
        ("AUC-PR", "Average precision of the continuous score vs point-wise labels (threshold-free)."),
        ("Range-Based F1", "Tatbul et al. 2018; alpha = 0, flat bias, reciprocal cardinality."),
        ("Composite F1", "Garg et al. 2021; point-wise precision x event-wise recall."),
        ("Runtime / Cost", f"Wall-clock incl. model fitting, 4 parallel workers. Cost = 0.804 CAD x DBU/h x s / 3600 "
                           f"with DBU/h = {dbu} (edit with --dbu-per-hour)."),
        ("Runs", f"{n_runs} scenario runs per (type, severity, method) cell."),
    ]
    hdr(ws, 1, 1, "Item"); hdr(ws, 1, 2, "Detail")
    for i, (a, b) in enumerate(lines, 2):
        ws.cell(i, 1, a).font = Font(bold=True)
        ws.cell(i, 2, b).alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 140
    # severity table
    r = len(lines) + 4
    hdr(ws, r, 1, "KPI"); hdr(ws, r, 2, "Low / Medium / High")
    for i, (k, v) in enumerate(SEVERITY.items(), 1):
        ws.cell(r + i, 1, k)
        ws.cell(r + i, 2, " / ".join(f"{v[s]:+.0%}" for s in SEVERITIES))


def method_summary(d, cols):
    """Equal weight over the 6 anomaly types and 3 severities.
    Raw mean, min-max normalised mean (per type & metric across methods), average rank."""
    cell = d.groupby(["anomaly", "severity", "method"])[cols].mean()
    by_type = cell.groupby(["anomaly", "method"])[METRICS].mean()
    norm = by_type.groupby("anomaly").transform(lambda c: (c - c.min()) / (c.max() - c.min()))
    rank = cell[METRICS].groupby(["anomaly", "severity"]).rank(ascending=False)
    out = pd.DataFrame(index=METHODS)
    for m in METRICS:
        out[f"{m} (raw)"] = by_type[m].groupby("method").mean()
    out["Mean raw score"] = out[[f"{m} (raw)" for m in METRICS]].mean(axis=1)
    for m in METRICS:
        out[f"{m} (norm)"] = norm[m].groupby("method").mean()
    out["Avg normalised score"] = out[[f"{m} (norm)" for m in METRICS]].mean(axis=1)
    out["Avg rank (1=best)"] = rank.groupby("method").mean().mean(axis=1)
    out["Runtime (ms / series)"] = cell["runtime_ms"].groupby("method").mean()
    out["Cost (CAD / 1k runs)"] = cell["cost_cad_per_1k"].groupby("method").mean()
    out.index.name = "method"
    return out.sort_values("Avg normalised score", ascending=False)


def write_results_md(summ, agg):
    lines = ["# Results - FCC MBA mobile (Jan-Nov 2022), injected anomalies", "",
             "Equal weight over 6 anomaly types x 3 severities (200 runs per cell). "
             "Normalised = min-max across methods per (type, metric), then averaged. "
             "Generated by `src/build_report.py`.", "",
             "## Method summary", "",
             "| Method | Affiliation F1 | AUC-PR | Range F1 | Composite F1 | Mean raw | Avg normalised | Avg rank | Runtime (ms) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m, r in summ.iterrows():
        lines.append(f"| {m} | {r['Affiliation-Based F1 (raw)']:.3f} | {r['AUC-PR (raw)']:.3f} | "
                     f"{r['Range-Based F1 (raw)']:.3f} | {r['Composite F1 (raw)']:.3f} | {r['Mean raw score']:.3f} | "
                     f"{r['Avg normalised score']:.3f} | {r['Avg rank (1=best)']:.2f} | {r['Runtime (ms / series)']:.1f} |")
    lines += ["", "## Mean of the 4 metrics by anomaly type (averaged over Low/Medium/High)", ""]
    t = agg[METRICS].mean(axis=1).groupby(["anomaly", "method"]).mean().unstack("method")[METHODS]
    lines.append("| Anomaly type | " + " | ".join(METHODS) + " |")
    lines.append("|---" * (len(METHODS) + 1) + "|")
    for a, r in t.loc[ANOMALY_TYPES].iterrows():
        best = r.idxmax()
        lines.append(f"| {a} | " + " | ".join(f"**{v:.3f}**" if k == best else f"{v:.3f}" for k, v in r.items()) + " |")
    rt = os.path.join(RES, "runtime_single_process.csv")
    if os.path.exists(rt):
        r = pd.read_csv(rt, index_col=0)
        lines += ["", "## Runtime under equal conditions", "",
                  "The runtime column above was measured inside the parallel benchmark runs, and the hybrid "
                  "was run separately under lighter CPU load, so it is not comparable across methods. Median "
                  "single-process timing on the same 14-day windows (National DL_THP & Latency, 30 windows):", "",
                  "| Method | Runtime (ms / series) | Cost (CAD / 1k runs, 1 DBU/h) |", "|---|---|---|"]
        for m, row in r.iterrows():
            lines.append(f"| {m} | {row.iloc[0]:.2f} | {row.iloc[1]:.5f} |")
    open(os.path.join(RES, "..", "RESULTS.md"), "w").write("\n".join(lines) + "\n")


def main(dbu=1.0):
    d = pd.read_csv(os.path.join(RES, "per_run_results.csv"))
    d["runtime_ms"] = d.runtime_s * 1000
    d["cost_cad_per_1k"] = d.cost_cad * 1000
    cols = METRICS + ["runtime_ms", "cost_cad_per_1k"]
    agg = d.groupby(["anomaly", "method", "severity"])[cols].mean()
    n_runs = int(d.groupby(["anomaly", "method", "severity"]).size().min())
    agg.round(4).to_csv(os.path.join(RES, "summary_type_method_severity.csv"))

    wb = Workbook()
    main_table(wb.active, agg, n_runs)

    std = d.groupby(["anomaly", "method", "severity"])[METRICS].agg(lambda x: 1.96 * x.std() / np.sqrt(len(x)))
    df_sheet(wb, "95% CI half-width", std.round(3))

    overall = d.groupby("method")[cols].mean().sort_values("AUC-PR", ascending=False)
    df_sheet(wb, "Overall ranking", overall)
    by_sev = d.groupby(["severity", "method"])[METRICS].mean().unstack("severity")
    by_sev.columns = [f"{a} | {b}" for a, b in by_sev.columns]
    df_sheet(wb, "By severity", by_sev)
    by_kpi = d.groupby(["kpi", "method"])[METRICS].mean()
    df_sheet(wb, "By KPI", by_kpi)
    by_grp = d.groupby(["group", "method"])[METRICS].mean()
    df_sheet(wb, "By carrier group", by_grp)
    best = (d.groupby(["anomaly", "severity", "method"])["AUC-PR"].mean().unstack("method"))
    best["Best (AUC-PR)"] = best.idxmax(axis=1)
    df_sheet(wb, "Best method per cell", best)
    pr = d.groupby(["anomaly", "method"])[["Aff_P", "Aff_R", "Range_P", "Range_R", "PW_Precision", "Event_Recall"]].mean()
    df_sheet(wb, "Precision-Recall detail", pr)
    summ = method_summary(d, cols)
    df_sheet(wb, "Method summary", summ)
    wb.move_sheet("Method summary", offset=-(len(wb.sheetnames) - 2))
    write_results_md(summ, agg)
    thr = d.groupby("method")["threshold"].mean().to_dict()
    methodology(wb, dbu, n_runs, thr)
    out = os.path.join(RES, "FCC_Mobile_Anomaly_Detection_Results.xlsx")
    wb.save(out)
    print("saved", out)
    print(overall.round(3).to_string())


if __name__ == "__main__":
    import sys
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

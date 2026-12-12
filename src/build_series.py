"""Aggregate FCC MBA mobile per-test records into hourly KPI time series.

KPIs (hourly, per group):
  DL_THP  median download throughput (Mbps)
  UL_THP  median upload throughput (Mbps)
  Latency median UDP round-trip time (ms)
  Jitter  median UDP jitter (ms)
  PacketLoss pooled UDP loss (%) = 100 * (sum sent - sum received) / sum sent
TTFB is not collected by the FCC MBA mobile app, so it is not built.
Groups: National (all tests) + T-Mobile, Verizon, AT&T (maxmind_isp).
"""
import os
import numpy as np
import pandas as pd
from load_fcc import load_all

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "series_hourly.csv")
START, END = "2022-01-01", "2022-11-30 23:00"
GROUPS = {"National": None, "T-Mobile": "T-Mobile USA",
          "Verizon": "Verizon Wireless", "AT&T": "AT&T Wireless"}

def hourly(df, col, how):
    s = df.set_index("ts")[col]
    return getattr(s.resample("1h"), how)()

def build():
    d = load_all()
    dl, ul, lt = d["dl"], d["ul"], d["lat"]
    dl = dl[dl.dl_Bps > 0].assign(v=lambda x: x.dl_Bps * 8 / 1e6)
    ul = ul[ul.ul_Bps > 0].assign(v=lambda x: x.ul_Bps * 8 / 1e6)
    lt = lt[(lt.packets_sent == 200) & (lt.packets_received <= lt.packets_sent)
            & (lt.rtt > 0) & (lt.rtt < 5e6) & (lt.jitter < 5e6)].copy()
    lt["rtt_ms"], lt["jit_ms"] = lt.rtt / 1e3, lt.jitter / 1e3
    lt["lost"] = lt.packets_sent - lt.packets_received
    idx = pd.date_range(START, END, freq="1h")
    frames = []
    for g, isp in GROUPS.items():
        f = (lambda x: x) if isp is None else (lambda x, isp=isp: x[x.maxmind_isp == isp])
        L = f(lt).set_index("ts")
        sent, lost = L.packets_sent.resample("1h").sum(), L.lost.resample("1h").sum()
        kpis = {
            "DL_THP": hourly(f(dl), "v", "median"),
            "UL_THP": hourly(f(ul), "v", "median"),
            "Latency": L.rtt_ms.resample("1h").median(),
            "Jitter": L.jit_ms.resample("1h").median(),
            "PacketLoss": (100 * lost / sent.replace(0, np.nan)),
            "n_tests": L.rtt_ms.resample("1h").size(),
        }
        df = pd.DataFrame(kpis).reindex(idx)
        df["group"] = g
        frames.append(df)
    out = pd.concat(frames).rename_axis("ts").reset_index()
    return out

if __name__ == "__main__":
    s = build()
    for g, df in s.groupby("group"):
        print(g, "missing frac:", df[["DL_THP","UL_THP","Latency","Jitter","PacketLoss"]].isna().mean().round(3).to_dict(),
              "median tests/h:", df.n_tests.median())
    print(s.groupby("group")[["DL_THP","UL_THP","Latency","Jitter","PacketLoss"]].median())
    s.to_csv(OUT, index=False)

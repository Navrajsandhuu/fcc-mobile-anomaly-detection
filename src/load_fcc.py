"""Load FCC Measuring Broadband America (MBA) mobile raw data into one tidy per-test table."""
import glob, os
import pandas as pd

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
KEY = ["key_year_month", "key_row_number"]
COMMON = KEY + ["dtime_utc_trunc", "device_environment_carrier_name", "maxmind_isp",
                "end_network_type", "successes", "failures"]
SPEC = {
    "download": ["bytes_sec"],
    "upload": ["bytes_sec"],
    "latency": ["rtt", "jitter", "packets_sent", "packets_received"],
}

def _files(kind):
    return sorted(glob.glob(os.path.join(RAW, "**", f"curr_mobile_{kind}-*.csv"), recursive=True))

def load_kind(kind):
    cols = COMMON + SPEC[kind]
    parts = [pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False) for f in _files(kind)]
    df = pd.concat(parts, ignore_index=True)
    df = df[(df["successes"] > 0) & (df["failures"] == 0)]
    return df

def load_all():
    dl = load_kind("download").rename(columns={"bytes_sec": "dl_Bps"})
    ul = load_kind("upload").rename(columns={"bytes_sec": "ul_Bps"})
    lt = load_kind("latency")
    out = {}
    for name, df in [("dl", dl), ("ul", ul), ("lat", lt)]:
        df = df.copy()
        df["ts"] = pd.to_datetime(df["dtime_utc_trunc"])
        out[name] = df
    return out

if __name__ == "__main__":
    d = load_all()
    for k, v in d.items():
        print(k, v.shape, v["ts"].min(), v["ts"].max())
    lt = d["lat"]
    print(lt["device_environment_carrier_name"].value_counts().head(12))
    print(lt["maxmind_isp"].value_counts().head(12))
    print(lt["end_network_type"].value_counts().head())
    h = lt.set_index("ts").resample("1h").size()
    print("tests/hour latency:", h.describe())
    lt["loss"] = 1 - lt["packets_received"] / lt["packets_sent"]
    print(lt[["rtt", "jitter", "loss"]].describe())
    print("hours w/ zero mean loss:", (lt.set_index("ts")["loss"].resample("1h").mean() == 0).mean())

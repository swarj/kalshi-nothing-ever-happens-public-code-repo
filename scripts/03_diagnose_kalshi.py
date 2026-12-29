"""
03_diagnose_kalshi.py  -  why did YES look overpriced at almost every price after rescoring?

Script 02 changed two things at once:
  (a) prices are taken before the *scheduled* close instead of the actual close;
  (b) snapshots with a bid-ask spread over 10c are dropped (unless traded).
Either could create a bias if it removes markets in a way related to how they
resolved. This script re-runs the calibration four ways (anchor x spread rule)
from the data you already have - no downloads - and shows who gets dropped.

Run (after 02, same folder):   python 03_diagnose_kalshi.py
Outputs: data/kalshi/out/diagnose/
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("rescore02", HERE / "02_rescore_kalshi.py")
r02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r02)

OUT = r02.OUT0 / "diagnose"
SHOW = ["1h", "1d", "7d", "30d"]
RANGES = [(0, .25, "YES<0.25"), (.25, .5, "0.25-0.5"), (.5, .75, "0.5-0.75"), (.75, 1, "YES>0.75")]


def gaps(d: pd.DataFrame, pcol: str) -> pd.DataFrame:
    rows = []
    for h in SHOW:
        x = d[(d["horizon"] == h) & d[pcol].between(0.01, 0.99)]
        for lo, hi, lab in RANGES:
            z = x[(x[pcol] > lo) & (x[pcol] <= hi)]
            if len(z) < 10:
                continue
            m, se, G = r02.mean_cl(z["yes"] - z[pcol], z["event_ticker"])
            rows.append({"horizon": h, "range": lab, "gap": m, "se": se, "n": len(z)})
    return pd.DataFrame(rows)


def main(client=None):
    OUT.mkdir(parents=True, exist_ok=True)
    client = client or r02.pull01.Client()
    s = pd.read_csv(r02.OUT0 / "sampled_markets.csv")
    s["yes"] = (s["result"] == "yes").astype(int)
    s["deadline"] = (~s["category"].isin(r02.EXCL_CATS)
                     & s["text"].str.contains(r02.DEADLINE, case=False, regex=True)
                     & ~s["text"].str.contains(r02.NUMERIC, case=False, regex=True))
    t = r02.fetch_schedule(client, s["ticker"].tolist())      # cached by script 02
    s = s.drop(columns=["open_time", "close_time"]).merge(
        t[["ticker", "open_time", "close_time"]], on="ticker", how="left")
    sched = r02.choose_schedule(t, s)
    c = pd.read_csv(r02.OUT0 / "candle_paths.csv.gz",
                    usecols=["ticker", "interval", "time", "yes_bid", "yes_ask", "trade", "volume"])
    c["time"] = pd.to_datetime(c["time"], utc=True, format="mixed")

    meta = s[["ticker", "event_ticker", "category", "deadline", "yes", "text"]]
    variants = {}
    for anchor in ["actual", "scheduled"]:
        s2 = s.copy()
        s2["sched"] = s2["close_time"] if anchor == "actual" else s2["ticker"].map(sched)
        d = r02.rescore(c, s2).merge(meta, on="ticker")
        # Price with no spread filter: the bid-ask midpoint whenever both quotes
        # exist, else the trade price. Computed here so it works with any copy of 02.
        mid = (d["bid"] + d["ask"]) / 2
        d["p_raw"] = mid.where(mid.gt(0) & mid.lt(1), d["p"])
        d = d[d["open_at_t"]]
        d.to_csv(OUT / f"snapshots_{anchor}.csv", index=False)
        variants[anchor] = d

    print("\n=== Calibration gap (outcome - price), SE clustered by event ===")
    print("negative = YES overpriced. Compare rows: which change flips the high-price bins?")
    allg = []
    for anchor, d in variants.items():
        for pcol, lab in [("p_raw", "no spread filter"), ("p", "spread <= 10c")]:
            g = gaps(d, pcol)
            g.insert(0, "variant", f"{anchor} close, {lab}")
            allg.append(g)
    allg = pd.concat(allg)
    allg.to_csv(OUT / "gap_by_variant.csv", index=False)
    wide = allg.assign(cell=allg["gap"].map("{:+.3f}".format) + " (" +
                       allg["se"].map("{:.3f}".format) + ")") \
               .pivot_table(index=["horizon", "variant"], columns="range", values="cell",
                            aggfunc="first")
    wide = wide.reindex(columns=[r[2] for r in RANGES])
    print(wide.to_string())

    print("\n=== Who does the spread filter drop? (scheduled anchor) ===")
    print("Share of snapshots dropped, by price range and how the market resolved.")
    d = variants["scheduled"]
    d = d[d["p_raw"].between(0.01, 0.99)].copy()
    d["range"] = pd.cut(d["p_raw"], [0, .25, .5, .75, 1], labels=[r[2] for r in RANGES])
    d["dropped"] = d["p"].isna()
    t1 = (d[d["horizon"].isin(SHOW)]
          .groupby(["horizon", "range", "yes"], observed=True)["dropped"]
          .agg(["mean", "size"]).round(2).unstack("yes"))
    print(t1.to_string())
    t1.to_csv(OUT / "drop_rates.csv")

    print("\n=== Who does the scheduled anchor remove? ===")
    a, b = variants["actual"], variants["scheduled"]
    for h in SHOW:
        ka = set(a.loc[(a["horizon"] == h) & a["p_raw"].notna(), "ticker"])
        kb = set(b.loc[(b["horizon"] == h) & b["p_raw"].notna(), "ticker"])
        gone = s[s["ticker"].isin(ka - kb)]
        added = s[s["ticker"].isin(kb - ka)]
        print(f"{h:>3}: removed {len(gone):,} (YES rate {gone['yes'].mean():.0%}), "
              f"added {len(added):,} (YES rate {added['yes'].mean() if len(added) else float('nan'):.0%})")

    print("\n=== 30 days out, YES priced 0.5-0.8 (scheduled anchor, spread-filtered) ===")
    z = b[(b["horizon"] == "30d") & b["p"].between(0.5, 0.8)].copy()
    z["closed_early_days"] = ((z["ticker"].map(sched) - z["ticker"].map(
        s.set_index("ticker")["close_time"])).dt.total_seconds() / 86400).round(1)
    cols = ["ticker", "category", "p", "spread", "yes", "closed_early_days", "text"]
    z[cols].sort_values("p").to_csv(OUT / "30d_midprice_markets.csv", index=False)
    print(f"{len(z)} markets in {z['event_ticker'].nunique()} events; YES rate {z['yes'].mean():.0%}")
    print(z.groupby("category")["yes"].agg(["size", "mean"]).round(2).to_string())
    print(f"\n[out] {OUT}/30d_midprice_markets.csv")


if __name__ == "__main__":
    main()

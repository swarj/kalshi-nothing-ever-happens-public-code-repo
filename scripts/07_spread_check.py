"""
07_spread_check.py  -  do very wide (but two-sided) books drive any headline result?

Script 02 uses the bid/ask midpoint whenever both sides are quoted, however wide
the spread. A 1c bid and 99c ask gives a 50c "price" nobody traded at. This
splits the main (checked-deadline) results by spread at the snapshot.

Run (after 04, same folder; no downloads):   python3 07_spread_check.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("rescore02", HERE / "02_rescore_kalshi.py")
r02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r02)

f = r02.OUT0 / "rescored_checked" / "market_horizon_prices.csv"
d = pd.read_csv(f)
d["book"] = pd.cut(d["spread"].where(d["good_book"]), [-1, 0.05, 0.10, 0.25, 1.0],
                   labels=["<=5c", "5-10c", "10-25c", ">25c"]).astype(str)
d.loc[~d["good_book"].astype(bool), "book"] = "last trade"
RANGES = [(0, .25, "YES<0.25"), (.25, .75, "0.25-0.75"), (.75, 1, "YES>0.75")]

print("=== Share of snapshots by book type (main spec) ===")
print(pd.crosstab(d["horizon"], d["book"], normalize="index").round(3).to_string())

rows = []
print("\n=== Gap (outcome - price) by price range and book type, SE clustered by event ===")
for h in r02.HORIZONS:
    for lo, hi, lab in RANGES:
        x = d[(d["horizon"] == h) & (d["p"] > lo) & (d["p"] <= hi)]
        parts = []
        for name, z in [("all", x), ("spread<=10c", x[x["book"].isin(["<=5c", "5-10c"])]),
                        ("spread>10c", x[x["book"].isin(["10-25c", ">25c"])]),
                        ("last trade", x[x["book"] == "last trade"])]:
            if len(z) < 20:
                parts.append(f"{name}: n={len(z)}")
                continue
            m, se, G = r02.mean_cl(z["gap"], z["event_ticker"])
            rows.append({"horizon": h, "range": lab, "subset": name, "gap": m, "se": se, "n": len(z)})
            parts.append(f"{name}: {m:+.3f} ({se:.3f}) n={len(z)}")
        print(f"{h:>3} {lab:>9} | " + " | ".join(parts))
out = r02.OUT0 / "spread_check"
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "gap_by_spread.csv", index=False)
print(f"\n[out] {out / 'gap_by_spread.csv'}")
print("Note: dropping wide books also selects on outcome (script 03), so read the "
      "tight-spread column as a check, not as the better estimate.")

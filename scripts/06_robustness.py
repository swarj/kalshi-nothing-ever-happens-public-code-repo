"""
06_robustness.py  -  the robustness checks the paper needs. No downloads.

1. Bid-ask bounce: is the daily price reversal from 05 (slope about -0.14) real,
   or just quotes bouncing between bid and ask in thin markets?
     - baseline (same as 05)
     - mids only, two-sided books with spread <= 10c on all three days used
     - today's change on the change TWO days ago (no shared price between them)
     - heavily traded days only (volume >= 100)
2. Inertia stages at the same price: in each stage of a market's life, how much
   more (or less) overpriced deadline YES is than other markets with the same price.
3. Longshot gap (YES < 25c) by horizon in subsamples: without sports, early vs late
   half of the sample period, and one random market per event.

Run (after 04 and 05, same folder):   python3 06_robustness.py
Outputs: data/kalshi/out/robustness/
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("inertia05", HERE / "05_inertia.py")
i05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(i05)
r02 = i05.r02

OUT = r02.OUT0 / "robustness"
TIGHT = 0.10                     # max spread for the mids-only bounce check
SPLIT_DATE = pd.Timestamp("2025-07-01", tz="UTC")


def slope(z: pd.DataFrame, y: str, x: str):
    z = z[z[y].notna() & z[x].notna()]
    b, se, G = r02.cluster_ols(z[y].to_numpy(float), [np.ones(len(z)), z[x].to_numpy(float)],
                               z["event_ticker"].to_numpy())
    return b[1], se[1], G


def bounce(c: pd.DataFrame) -> None:
    print("\n=== 1. Is the daily reversal bid-ask bounce? (slope of today's change on an earlier one) ===")
    x = c.copy()
    g = x.groupby("ticker")
    x["dp"] = g["p"].diff()
    x["dp_lag"] = g["dp"].shift()
    x["dp_lag2"] = g["dp"].shift(2)
    x["mid"] = (x["yes_bid"] + x["yes_ask"]) / 2
    x["dm"] = g["mid"].diff()
    x["dm_lag"] = x.groupby("ticker")["dm"].shift()
    x["dm_lag2"] = x.groupby("ticker")["dm"].shift(2)
    day = g["time"].diff().dt.total_seconds().div(86400).round()
    x["consec"] = (day == 1) & (day.groupby(x["ticker"]).shift() == 1)
    x["consec3"] = x["consec"] & (day.groupby(x["ticker"]).shift(2) == 1)
    tight = ((x["yes_bid"] > 0) & (x["yes_ask"] < 1)
             & ((x["yes_ask"] - x["yes_bid"]) <= TIGHT)).astype(bool)
    x["tight3"] = tight & tight.groupby(x["ticker"]).shift(1, fill_value=False) \
                        & tight.groupby(x["ticker"]).shift(2, fill_value=False)
    x["tight4"] = x["tight3"] & tight.groupby(x["ticker"]).shift(3, fill_value=False)
    base = x[x["consec"] & x["dp"].notna() & x["dp_lag"].notna()
             & (x["volume"].fillna(0) >= i05.MIN_DAILY_VOLUME)
             & (x["time"] < x["close_time"] - pd.Timedelta(days=1))]
    lag2 = x[x["consec3"] & x["dp"].notna() & x["dp_lag2"].notna()
             & (x["volume"].fillna(0) >= i05.MIN_DAILY_VOLUME)
             & (x["time"] < x["close_time"] - pd.Timedelta(days=1))]
    specs = [
        ("baseline (as in 05)", base, "dp", "dp_lag"),
        (f"mids only, spread <= {TIGHT:.2f} all 3 days", base[base["tight3"]], "dm", "dm_lag"),
        ("change two days earlier", lag2, "dp", "dp_lag2"),
        (f"mids, two days earlier, spread <= {TIGHT:.2f}", lag2[lag2["tight4"]], "dm", "dm_lag2"),
        ("volume >= 100 that day", base[base["volume"] >= 100], "dp", "dp_lag"),
    ]
    rows = []
    for lab, z0, ycol, xcol in specs:
        for grp, z in [("all", z0), ("deadline", z0[z0["deadline"]]), ("other", z0[~z0["deadline"]])]:
            z = z[z[ycol].notna() & z[xcol].notna()]
            if len(z) < 100:
                print(f"{lab:45s} {grp:8s}: too few market-days ({len(z)})")
                continue
            b, se, G = slope(z, ycol, xcol)
            rows.append({"spec": lab, "group": grp, "slope": b, "se": se, "n_days": len(z), "events": G})
            print(f"{lab:45s} {grp:8s}: slope {b:+.3f} (SE {se:.3f}), {len(z):,} days, {G:,} events")
    pd.DataFrame(rows).to_csv(OUT / "bounce_checks.csv", index=False)
    print("Reading: if the reversal is bounce, it shrinks toward 0 with tight mids and at lag 2.")


def stages_same_price(c: pd.DataFrame) -> None:
    print("\n=== 2. Deadline minus other markets, same price, by stage (gap ~ deadline + price bins) ===")
    print("negative = deadline YES more overpriced than other markets at that price and stage")
    x = c[c["p"].between(0.01, 0.99) & (c["sched"] - c["open_time"] > pd.Timedelta(days=3))].copy()
    x["stage"] = pd.cut(x["left"], [s[1] for s in i05.STAGES[::-1]] + [1.0],
                        labels=[s[2] for s in i05.STAGES[::-1]], include_lowest=True)
    mids = {lab: (hi + lo) / 2 for hi, lo, lab in i05.STAGES}
    x["dist"] = (x["left"] - x["stage"].map(mids).astype(float)).abs()
    x = x.sort_values("dist").groupby(["ticker", "stage"], observed=True).head(1)
    x["gap"] = x["yes"] - x["p"]
    rows = []
    for _, _, st in i05.STAGES:
        z = x[x["stage"] == st]
        if z["deadline"].sum() < 30:
            continue
        B = pd.get_dummies(pd.cut(z["p"], [0, .1, .25, .5, .75, 1], include_lowest=True)) \
              .astype(float).to_numpy()
        b, se, G = r02.cluster_ols(z["gap"].to_numpy(float),
                                   [z["deadline"].astype(float).to_numpy(), B],
                                   z["event_ticker"].to_numpy())
        rows.append({"stage": st, "deadline_minus_other": b[0], "se": se[0],
                     "n_deadline": int(z["deadline"].sum()), "n": len(z), "events": G})
        print(f"{st:13s}: {b[0]:+.3f} (SE {se[0]:.3f})  deadline n={int(z['deadline'].sum())}, all n={len(z)}")
    pd.DataFrame(rows).to_csv(OUT / "stages_same_price.csv", index=False)


def subsamples(s: pd.DataFrame) -> None:
    print("\n=== 3. Longshot gap, YES < 0.25, by subsample (clustered SE) ===")
    f = r02.OUT0 / "rescored_checked" / "market_horizon_prices.csv"
    if not f.exists():
        raise SystemExit(f"Missing {f}: run 04_check_deadlines.py first.")
    d = pd.read_csv(f)
    d = d[(d["p"] > 0) & (d["p"] <= 0.25)].merge(s[["ticker", "close_time"]], on="ticker", how="left")
    one = (d[["event_ticker", "ticker"]].drop_duplicates("ticker")
             .sample(frac=1, random_state=0).drop_duplicates("event_ticker")["ticker"])
    subs = [("all", d),
            ("no sports", d[d["category"] != "Sports"]),
            (f"closed before {SPLIT_DATE:%b %Y}", d[d["close_time"] < SPLIT_DATE]),
            (f"closed {SPLIT_DATE:%b %Y} or later", d[d["close_time"] >= SPLIT_DATE]),
            ("one market per event", d[d["ticker"].isin(one)])]
    rows = []
    for lab, z0 in subs:
        parts = []
        for h in r02.HORIZONS:
            z = z0[z0["horizon"] == h]
            if len(z) < 30:
                parts.append(f"{h}: n<30")
                continue
            m, se, G = r02.mean_cl(z["gap"], z["event_ticker"])
            rc, sec, _ = r02.mean_cl(z["ret_no_cost"], z["event_ticker"])
            rows.append({"subsample": lab, "horizon": h, "gap": m, "se": se, "n": len(z), "events": G,
                         "no_return_after_cost": rc, "no_return_se": sec})
            parts.append(f"{h} {m:+.3f} ({se:.3f}) n={len(z)}")
        print(f"{lab:28s} " + " | ".join(parts))
    pd.DataFrame(rows).to_csv(OUT / "longshot_subsamples.csv", index=False)
    print("(No returns after costs for each cell are in longshot_subsamples.csv)")


def main(client=None):
    OUT.mkdir(parents=True, exist_ok=True)
    client = client or r02.pull01.Client()
    s = i05.load_markets(client)
    c = i05.daily_prices(s)
    bounce(c)
    stages_same_price(c)
    subsamples(s)
    print(f"\n[out] {OUT}")


if __name__ == "__main__":
    main()

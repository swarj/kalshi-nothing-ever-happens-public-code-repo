"""
02_rescore_kalshi.py  -  fix two measurement problems in the first Kalshi run

Run this after 01_pull_kalshi.py, from the same folder. It downloads only a
little metadata (~6,000 markets, about 2 minutes) and reuses the saved candles.

Problem 1: early closes. "Will X happen before <date>?" markets close the moment
X happens. Script 01 measured prices N hours/days before the *actual* close, so
for YES markets the clock started at the event and for NO markets at the
deadline. That mixes two different reference points and biases the comparison.
Fix: measure prices before the *scheduled* close (the deadline), and only for
markets still open at that moment - which is exactly what a trader could bet on.

Problem 2: empty order books. A market with no bid or no ask has a meaningless
"midpoint" (often 50 cents). That produced the oversized 45-50 cent bin. Fix:
require a two-sided book (bid > 0 and ask < 1), else use a trade in that candle.
A tighter spread cap (--max-spread 0.10) is available as a robustness check, but
script 03 showed it drops markets unevenly by outcome, so it is not the default.

It also adds a second classification, "deadline" markets (YES = something
happens by a date), which is the bet "nothing ever happens" is really about,
and reports event-clustered standard errors throughout.

Run
    python 02_rescore_kalshi.py
Outputs: data/kalshi/out/rescored/
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pull01", HERE / "01_pull_kalshi.py")
pull01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pull01)

RAW, OUT0 = pull01.RAW, pull01.OUT
OUT = OUT0 / "rescored"
HORIZONS = {"1h": 3600, "6h": 6 * 3600, "1d": 86400, "7d": 7 * 86400, "30d": 30 * 86400}
ANCHOR = "scheduled"
MAX_SPREAD = 0.99   # i.e. only require a two-sided book; see --max-spread
FEE_RATE = pull01.FEE_RATE
TIME_FIELDS = ["close_time", "expected_expiration_time", "latest_expiration_time",
               "expiration_time", "settlement_ts", "open_time"]

# "YES = something happens by a deadline" (not a numeric threshold, not a
# who-wins/what-will-they-say market). A first pass: hand-check deadline_markets.csv.
EXCL_CATS = {"Sports", "Mentions"}
MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
DEADLINE = (rf"\b(?:before|by)\s+(?:{MON}|\d|20\d\d|the midterms|election day|"
            r"trump's inauguration|end of)|\b(?:this year|in 20\d\d\?|"
            r"in (?:his|her) first 100 days|before 20\d\d)")
NUMERIC = (r"\b(?:above|below|at least|more than|less than|between|or more|or fewer)\b|"
           r"\d+(?:\.\d+)?\s*%|\bhow (?:many|much|large|high|long)\b|\bbefore \$")


# ----------------------------------------------------------------- metadata
def fetch_schedule(client, tickers: list[str]) -> pd.DataFrame:
    path = RAW / "sampled_market_times.jsonl"
    have = {}
    if path.exists():
        for l in path.open():
            r = json.loads(l)
            have[r["ticker"]] = r
    todo = [t for t in tickers if t not in have]
    print(f"[times] {len(have):,} cached, fetching {len(todo):,}")
    with path.open("a") as f:
        for i in range(0, len(todo), 100):
            batch = todo[i:i + 100]
            got = {}
            for api in ["/historical/markets", "/markets"]:
                left = [t for t in batch if t not in got]
                if not left:
                    break
                try:
                    js = client.get(api, {"tickers": ",".join(left), "limit": 1000})
                    for m in js.get("markets", []) or []:
                        got[m["ticker"]] = m
                except requests.HTTPError:
                    pass
            for t in batch:
                m = got.get(t)
                if m is None:
                    try:
                        m = client.get(f"/markets/{t}").get("market")
                    except requests.HTTPError:
                        m = None
                r = {"ticker": t, **{k: (m or {}).get(k) for k in TIME_FIELDS}}
                f.write(json.dumps(r) + "\n")
                have[t] = r
            if (i // 100 + 1) % 10 == 0:
                print(f"[times] {min(i + 100, len(todo)):,}/{len(todo):,}")
    df = pd.DataFrame(have.values())
    for c in TIME_FIELDS:
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce", format="mixed")
    return df


def choose_schedule(t: pd.DataFrame, s: pd.DataFrame) -> pd.Series:
    """Recover each market's scheduled close.

    Kalshi's expiration fields often sit a fixed buffer after the scheduled
    close. NO-resolved markets never close early, so for them actual close =
    scheduled close; that tells us the buffer for each series. Subtracting it
    from the expiration field gives the scheduled close for every market,
    including YES markets that closed early. We pick the field that best
    separates early closers while matching NO markets exactly.
    """
    d = s[["ticker", "series_ticker", "deadline", "yes"]].merge(t, on="ticker")
    no = d[d["yes"] == 0]
    early_yes = d[(d["deadline"]) & (d["yes"] == 1)]
    print("\n=== Which time field recovers the scheduled deadline? ===")
    best, best_score, best_sched = None, -1.0, None
    for c in ["expected_expiration_time", "latest_expiration_time", "expiration_time"]:
        if c not in d or d[c].isna().mean() > 0.5:
            continue
        off = (d[c] - d["close_time"]).dt.total_seconds()
        d["_off"] = off
        ser_off = d[d["yes"] == 0].groupby("series_ticker")["_off"].median()
        glob = d.loc[d["yes"] == 0, "_off"].median()
        buf = d["series_ticker"].map(ser_off).fillna(glob)
        sched = d[c] - pd.to_timedelta(buf, unit="s")
        sched = sched.where(sched > d["close_time"], d["close_time"])   # never before actual close
        diff_h = (sched - d["close_time"]).dt.total_seconds() / 3600
        exact_no = (diff_h[d["yes"] == 0].abs() < 1).mean()
        sep_yes = (diff_h[early_yes.index] > 1).mean() if len(early_yes) else 0
        print(f"{c}: buffer median {glob / 3600:.1f}h; NO markets matched {exact_no:.0%}; "
              f"YES deadline markets shown as closing early {sep_yes:.0%}")
        score = sep_yes if exact_no >= 0.8 else -1
        if score > best_score:
            best, best_score, best_sched = c, score, pd.Series(sched.to_numpy(), index=d["ticker"])
    if best is None or best_score < 0.3:
        print("WARNING: no field recovers the deadline well. Falling back to the actual "
              "close (the deadline results below are then NOT fixed).")
        return t.set_index("ticker")["close_time"]
    print(f"-> using {best} minus its per-series buffer as the scheduled close")
    return best_sched


# ----------------------------------------------------------------- prices
def rescore(candles: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    c = candles.sort_values("time")
    groups = dict(tuple(c.groupby("ticker")))
    for m in s.itertuples(index=False):
        g = groups.get(m.ticker)
        if g is None:
            continue
        for lab, sec in HORIZONS.items():
            t = m.sched - pd.Timedelta(seconds=sec)
            rec = {"ticker": m.ticker, "horizon": lab, "t": t, "open_at_t": False}
            # Must already be open and not yet closed at t (otherwise no bet possible)
            if pd.isna(t) or (pd.notna(m.open_time) and m.open_time > t) or m.close_time <= t:
                rows.append(rec)
                continue
            rec["open_at_t"] = True
            interval, stale = (60, pd.Timedelta(hours=2)) if sec < 86400 else \
                              (1440, pd.Timedelta(days=1.5))
            cand = g[(g["interval"] == interval) & (g["time"] <= t) & (g["time"] >= t - stale)]
            if cand.empty and interval == 60:
                cand = g[(g["interval"] == 1440) & (g["time"] <= t) &
                         (g["time"] >= t - pd.Timedelta(days=1.5))]
            if cand.empty:
                rows.append(rec)
                continue
            r = cand.iloc[-1]
            bid, ask, trade, vol = r["yes_bid"], r["yes_ask"], r["trade"], r["volume"]
            spread = ask - bid if pd.notna(bid) and pd.notna(ask) else np.nan
            good_book = pd.notna(spread) and 0 < bid and ask < 1 and spread <= MAX_SPREAD
            traded = pd.notna(trade) and 0 < trade < 1 and (vol or 0) > 0
            if good_book:
                p = (bid + ask) / 2
            elif traded:
                p = trade
            else:
                p = np.nan
            mid = (bid + ask) / 2 if pd.notna(spread) else np.nan
            p_raw = mid if pd.notna(mid) and 0 < mid < 1 else (trade if traded else np.nan)
            rec.update({"p": p, "p_raw": p_raw, "trade": trade, "bid": bid, "ask": ask, "spread": spread,
                        "good_book": good_book, "traded": traded})
            rows.append(rec)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- stats
def cluster_ols(y, X, groups):
    X = np.column_stack(X)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for idx in pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).indices.values():
        sg = X[idx].T @ e[idx]
        meat += np.outer(sg, sg)
    G, (n, k) = len(set(groups)), X.shape
    adj = G / max(G - 1, 1) * (n - 1) / max(n - k, 1)
    return b, np.sqrt(np.diag(adj * XtXi @ meat @ XtXi)), G


def mean_cl(x: pd.Series, g: pd.Series):
    b, se, G = cluster_ols(x.to_numpy(float), [np.ones(len(x))], g.to_numpy())
    return b[0], se[0], G


def analyse(d: pd.DataFrame) -> None:
    d = d[d["p"].between(0.01, 0.99)].copy()
    d["gap"] = d["yes"] - d["p"]
    no_cost = (1 - d["bid"]).where(d["good_book"], 1 - d["p"])
    d["ret_no_mid"] = (1 - d["yes"]) / (1 - d["p"]) - 1
    d["ret_no_cost"] = (1 - d["yes"]) / (no_cost + FEE_RATE * no_cost * (1 - no_cost)) - 1
    d.to_csv(OUT / "market_horizon_prices.csv", index=False)

    print(f"\n=== Calibration (horizons before the {ANCHOR} close; max spread {MAX_SPREAD:g}) ===")
    d["bin"] = pd.cut(d["p"], np.round(np.arange(0, 1.0001, 0.1), 1), include_lowest=True)
    cal = (d.groupby(["horizon", "bin"], observed=True)
             .agg(n=("yes", "size"), mean_price=("p", "mean"), yes_rate=("yes", "mean"))
             .reset_index())
    cal["gap"] = cal["yes_rate"] - cal["mean_price"]
    cal["horizon"] = pd.Categorical(cal["horizon"], list(HORIZONS), ordered=True)
    cal = cal.sort_values(["horizon", "bin"])
    cal.to_csv(OUT / "calibration.csv", index=False)
    print(cal.round(3).to_string(index=False))

    print("\n=== Longshot bias: mean(outcome - price), SE clustered by event ===")
    lines = []
    for h in HORIZONS:
        x = d[d["horizon"] == h]
        parts = []
        for lo, hi, lab in [(0, .25, "YES<0.25"), (.25, .75, "0.25-0.75"), (.75, 1, "YES>0.75")]:
            z = x[(x["p"] > lo) & (x["p"] <= hi)]
            if len(z) > 10:
                m, se, G = mean_cl(z["gap"], z["event_ticker"])
                parts.append(f"{lab}: {m:+.3f} ({se:.3f}) n={len(z)}")
                lines.append({"horizon": h, "range": lab, "gap": m, "se": se, "n": len(z), "events": G})
        print(h, " | ".join(parts))
    pd.DataFrame(lines).to_csv(OUT / "longshot_bias.csv", index=False)

    print("\n=== Gap by price range and event type (mutually exclusive sets can have an overround) ===")
    me_rows = []
    me_flag = d["mutually_exclusive"].astype("boolean").fillna(False).astype(bool)
    for h in HORIZONS:
        for lo, hi, rlab in [(0, .25, "YES<0.25"), (.25, .5, "0.25-0.5"),
                             (.5, .75, "0.5-0.75"), (.75, 1, "YES>0.75")]:
            parts = []
            for me, lab in [(True, "mutually exclusive"), (False, "other")]:
                z = d[(d["horizon"] == h) & (d["p"] > lo) & (d["p"] <= hi) & (me_flag == me)]
                if len(z) > 10:
                    m, se, G = mean_cl(z["gap"], z["event_ticker"])
                    parts.append(f"{lab}: {m:+.3f} ({se:.3f}) n={len(z)}")
                    me_rows.append({"horizon": h, "range": rlab, "mutually_exclusive": me,
                                    "gap": m, "se": se, "n": len(z), "events": G})
            print(f"{h:>3} {rlab:>9}", " | ".join(parts))
    pd.DataFrame(me_rows).to_csv(OUT / "gap_by_event_type.csv", index=False)

    print("\n=== Return per $1 buying NO when YES <= 0.25 (clustered SE) ===")
    for h in HORIZONS:
        z = d[(d["horizon"] == h) & (d["p"] <= 0.25)]
        if len(z) > 10:
            m1, s1, G = mean_cl(z["ret_no_mid"], z["event_ticker"])
            m2, s2, _ = mean_cl(z["ret_no_cost"], z["event_ticker"])
            print(f"{h:>3}: at mid {m1:+.4f} ({s1:.4f}); after spread+fee {m2:+.4f} ({s2:.4f}); "
                  f"n={len(z)}, events={G}")

    print("\n=== Extra YES overpricing on flagged markets at the same price ===")
    print("(gap ~ flag + price-bin dummies; negative = YES overpriced = 'nothing ever happens')")
    res = []
    for flag in ["deadline", "drama"]:
        for h in HORIZONS:
            x = d[d["horizon"] == h].copy()
            if x[flag].sum() < 15:
                continue
            x["b6"] = pd.cut(x["p"], [0, .1, .25, .5, .75, .9, 1], include_lowest=True)
            B = pd.get_dummies(x["b6"]).astype(float).to_numpy()
            b, se, G = cluster_ols(x["gap"].to_numpy(float),
                                   [x[flag].astype(float).to_numpy(), B],
                                   x["event_ticker"].to_numpy())
            res.append({"flag": flag, "horizon": h, "coef": b[0], "se": se[0],
                        "n_flagged": int(x[flag].sum()), "events": G})
            print(f"{flag:8s} {h:>3}: {b[0]:+.3f} (SE {se[0]:.3f})  flagged n={int(x[flag].sum())}")
    pd.DataFrame(res).to_csv(OUT / "flag_tests.csv", index=False)

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.plot([0, 1], [0, 1], color="gray", lw=1, ls="--", label="perfect calibration")
        for h in ["1h", "1d", "7d", "30d"]:
            g = cal[cal["horizon"] == h]
            if len(g):
                se = np.sqrt(g["yes_rate"] * (1 - g["yes_rate"]) / g["n"])
                ax.errorbar(g["mean_price"], g["yes_rate"], yerr=1.96 * se, marker="o",
                            ms=4, lw=1.2, capsize=2, label=f"{h} before {ANCHOR} close")
        ax.set_xlabel("YES price")
        ax.set_ylabel("Share that resolved YES")
        ax.set_title(f"Kalshi calibration ({ANCHOR} close)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "calibration.png", dpi=150)
        print(f"\n[plot] {OUT / 'calibration.png'}")
    except ImportError:
        pass


def main(client=None):
    import argparse
    global MAX_SPREAD, OUT, ANCHOR
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", choices=["scheduled", "actual"], default="scheduled",
                    help="measure horizons before the scheduled (default) or actual close")
    ap.add_argument("--max-spread", type=float, default=MAX_SPREAD,
                    help="drop snapshots with a wider bid-ask spread (default: two-sided book only)")
    args = ap.parse_args()
    MAX_SPREAD = args.max_spread
    ANCHOR = args.anchor
    if args.anchor != "scheduled" or MAX_SPREAD < 0.99:
        OUT = OUT0 / f"rescored_{args.anchor}_spread{MAX_SPREAD:g}"
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"[settings] anchor={args.anchor}, max spread={MAX_SPREAD:g}; outputs -> {OUT}")
    client = client or pull01.Client()
    s = pd.read_csv(OUT0 / "sampled_markets.csv")
    s["yes"] = (s["result"] == "yes").astype(int)
    s["deadline"] = (~s["category"].isin(EXCL_CATS)
                     & s["text"].str.contains(DEADLINE, case=False, regex=True)
                     & ~s["text"].str.contains(NUMERIC, case=False, regex=True))
    s.loc[s["deadline"], ["ticker", "event_ticker", "category", "text", "result"]] \
        .to_csv(OUT / "deadline_markets.csv", index=False)
    print(f"[flags] deadline markets: {s['deadline'].sum()} "
          f"({s.loc[s['deadline'], 'event_ticker'].nunique()} events); "
          f"keyword 'drama' markets: {s['drama'].sum()}")

    t = fetch_schedule(client, s["ticker"].tolist())
    s = s.drop(columns=["open_time", "close_time"]).merge(
        t[["ticker", "open_time", "close_time"]], on="ticker", how="left")
    s["sched"] = s["ticker"].map(choose_schedule(t, s))
    if args.anchor == "actual":
        s["sched"] = s["close_time"]
    s["closed_early_h"] = (s["sched"] - s["close_time"]).dt.total_seconds() / 3600
    print("\n=== Hours between actual and scheduled close (median) ===")
    print(s.groupby(["deadline", "result"])["closed_early_h"].median().round(1).to_string())

    print("[candles] reading candle_paths.csv.gz")
    c = pd.read_csv(OUT0 / "candle_paths.csv.gz",
                    usecols=["ticker", "interval", "time", "yes_bid", "yes_ask", "trade", "volume"])
    c["time"] = pd.to_datetime(c["time"], utc=True, format="mixed")
    prices = rescore(c, s)
    ok = prices[prices["open_at_t"]]
    print("\n=== Snapshots per horizon ===")
    print(pd.DataFrame({
        "open_at_t": ok.groupby("horizon").size(),
        "priced": ok.groupby("horizon")["p"].apply(lambda x: x.notna().sum()),
        "wide_spread_dropped": ok.groupby("horizon").apply(
            lambda x: int((x["p"].isna() & x["spread"].notna()).sum()), include_groups=False),
    }).reindex(list(HORIZONS)).to_string())
    if "mutually_exclusive" not in s:
        s["mutually_exclusive"] = np.nan
    d = prices.merge(s[["ticker", "event_ticker", "category", "deadline", "drama", "yes",
                        "mutually_exclusive"]],
                     on="ticker")
    analyse(d)


if __name__ == "__main__":
    main()

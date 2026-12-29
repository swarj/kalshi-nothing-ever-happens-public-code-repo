"""
05_inertia.py  -  the "inertia" section: do prices drift down too slowly while
nothing happens, and do price moves continue (underreaction)?

Uses the deadlines as corrected by 04_check_deadlines.py (misdated markets
get deadline = actual close) and the full daily price paths saved by script 01.
No downloads.

Part A - status-quo inertia (deadline markets: YES = something happens by a date)
  Each market's life is split by the share of time left before its deadline
  (100-75%, 75-50%, 50-25%, 25-10%, last 10%). One price per stage per market.
  If traders are slow to accept that nothing is happening, YES stays too
  expensive late in the window: outcome - price turns more negative as the
  deadline approaches. Non-deadline markets are shown as a comparison.

Part B - slow prices
  Regress each day's price change on the previous day's, in actively traded
  markets. In an efficient market the slope is ~0. Positive = moves continue
  (underreaction); negative = moves reverse (overreaction or noise).

Run (after 04, same folder):   python3 05_inertia.py
Outputs: data/kalshi/out/inertia/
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

OUT = r02.OUT0 / "inertia"
STAGES = [(1.0, 0.75, "100-75% left"), (0.75, 0.5, "75-50% left"), (0.5, 0.25, "50-25% left"),
          (0.25, 0.10, "25-10% left"), (0.10, 0.0, "last 10%")]
MIN_DAILY_VOLUME = 10      # contracts traded that day, for the slow-price test


def load_markets(client) -> pd.DataFrame:
    s = pd.read_csv(r02.OUT0 / "sampled_markets.csv")
    s["yes"] = (s["result"] == "yes").astype(int)
    s["deadline"] = (~s["category"].isin(r02.EXCL_CATS)
                     & s["text"].str.contains(r02.DEADLINE, case=False, regex=True)
                     & ~s["text"].str.contains(r02.NUMERIC, case=False, regex=True))
    t = r02.fetch_schedule(client, s["ticker"].tolist())          # cached
    s = s.drop(columns=["open_time", "close_time"]).merge(
        t[["ticker", "open_time", "close_time"]], on="ticker", how="left")
    s["sched"] = s["close_time"]
    ec_path = r02.OUT0 / "deadline_check" / "early_closers.csv"
    if not ec_path.exists():
        raise SystemExit(f"Missing {ec_path}: run 04_check_deadlines.py first.")
    ec = pd.read_csv(ec_path)
    ec["sched"] = pd.to_datetime(ec["sched"], utc=True, format="mixed")
    # keep the rebuilt deadline only where it was not shown to be misdated
    vcol = "verdict_final" if "verdict_final" in ec else "verdict"
    if vcol == "verdict":
        print("[deadlines] NOTE: early_closers.csv is from an older 04; re-run 04 for the final verdicts")
    good = ec[ec[vcol] != "misdated"].set_index("ticker")["sched"]
    m = s["ticker"].isin(good.index)
    # cast both to nanoseconds first: rebuilt deadlines can carry sub-microsecond
    # parts, and newer pandas refuses to put them into a microsecond column
    s["sched"] = s["sched"].astype("datetime64[ns, UTC]")
    rebuilt = s["ticker"].map(good.astype("datetime64[ns, UTC]"))
    s["sched"] = rebuilt.where(m, s["sched"])
    print(f"[deadlines] {m.sum():,} markets keep a rebuilt (earlier-than-close) deadline; "
          f"{(ec[vcol] == 'misdated').sum():,} misdated ones use the actual close")
    return s


def daily_prices(s: pd.DataFrame) -> pd.DataFrame:
    c = pd.read_csv(r02.OUT0 / "candle_paths.csv.gz",
                    usecols=["ticker", "interval", "time", "yes_bid", "yes_ask", "trade", "volume"])
    c = c[c["interval"] == 1440].copy()
    c["time"] = pd.to_datetime(c["time"], utc=True, format="mixed")
    two_sided = (c["yes_bid"] > 0) & (c["yes_ask"] < 1)
    mid = (c["yes_bid"] + c["yes_ask"]) / 2
    traded = c["trade"].between(0.001, 0.999) & (c["volume"].fillna(0) > 0)
    c["p"] = np.where(two_sided, mid, np.where(traded, c["trade"], np.nan))
    c = c.merge(s[["ticker", "event_ticker", "category", "deadline", "yes", "open_time",
                   "close_time", "sched"]], on="ticker")
    c = c[(c["time"] < c["close_time"]) & (c["time"] >= c["open_time"])]   # while open
    life = (c["sched"] - c["open_time"]).dt.total_seconds()
    c["left"] = ((c["sched"] - c["time"]).dt.total_seconds() / life).clip(0, 1)
    return c.sort_values(["ticker", "time"])


def part_a(c: pd.DataFrame) -> None:
    print("\n=== A. Status-quo inertia: outcome - price by share of time left (clustered SE) ===")
    print("negative = YES too expensive. Inertia: deadline markets get MORE negative late.")
    x = c[c["p"].between(0.01, 0.99) & (c["sched"] - c["open_time"] > pd.Timedelta(days=3))].copy()
    x["stage"] = pd.cut(x["left"], [s[1] for s in STAGES[::-1]] + [1.0],
                        labels=[s[2] for s in STAGES[::-1]], include_lowest=True)
    # one snapshot per market per stage: the one nearest the middle of the stage
    mids = {lab: (hi + lo) / 2 for hi, lo, lab in STAGES}
    x["dist"] = (x["left"] - x["stage"].map(mids).astype(float)).abs()
    x = x.sort_values("dist").groupby(["ticker", "stage"], observed=True).head(1)
    x["gap"] = x["yes"] - x["p"]
    rows = []
    for dl, lab in [(True, "deadline"), (False, "other")]:
        for _, _, st in STAGES:
            z = x[(x["deadline"] == dl) & (x["stage"] == st)]
            if len(z) < 15:
                continue
            m, se, G = r02.mean_cl(z["gap"], z["event_ticker"])
            yes_rate = z["yes"].mean()
            rows.append({"group": lab, "stage": st, "gap": m, "se": se, "n": len(z),
                         "events": G, "mean_price": z["p"].mean(), "yes_rate": yes_rate})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "inertia_by_stage.csv", index=False)
    print(t.round(3).to_string(index=False))

    # Same, holding price fixed: gap ~ price-bin dummies + late-stage dummy, deadline only
    d = x[x["deadline"]].copy()
    if len(d) > 50:
        d["late"] = d["stage"].isin(["25-10% left", "last 10%"]).astype(float)
        B = pd.get_dummies(pd.cut(d["p"], [0, .1, .25, .5, .75, 1], include_lowest=True)) \
              .astype(float).to_numpy()
        b, se, G = r02.cluster_ols(d["gap"].to_numpy(float), [d["late"].to_numpy(), B],
                                   d["event_ticker"].to_numpy())
        print(f"\nDeadline markets, late (last 25%) vs early, same price: {b[0]:+.3f} "
              f"(SE {se[0]:.3f}), {G} events. Negative = YES relatively too expensive late.")

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4))
        order = [s[2] for s in STAGES]
        for lab, g in t.groupby("group"):
            g = g.set_index("stage").reindex(order).dropna(subset=["gap"])
            xs = [order.index(i) for i in g.index]
            ax.errorbar(xs, g["gap"], yerr=1.96 * g["se"], marker="o", capsize=3, label=lab)
        ax.axhline(0, color="gray", lw=1, ls="--")
        ax.set_xticks(range(len(order)), order, rotation=15, fontsize=8)
        ax.set_ylabel("Outcome - YES price")
        ax.set_title("Do YES prices fall too slowly while nothing happens?")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / "inertia_by_stage.png", dpi=150)
        print(f"[plot] {OUT / 'inertia_by_stage.png'}")
    except ImportError:
        pass


def part_b(c: pd.DataFrame) -> None:
    print("\n=== B. Slow prices: today's price change on yesterday's (clustered SE) ===")
    x = c.copy()
    x["dp"] = x.groupby("ticker")["p"].diff()
    x["dp_lag"] = x.groupby("ticker")["dp"].shift()
    gap_days = x.groupby("ticker")["time"].diff().dt.total_seconds() / 86400
    x = x[(gap_days.round() == 1) & x["dp"].notna() & x["dp_lag"].notna()
          & (x["volume"].fillna(0) >= MIN_DAILY_VOLUME)
          & (x["time"] < x["close_time"] - pd.Timedelta(days=1))]   # skip resolution day
    rows = []
    for lab, z in [("all", x), ("deadline", x[x["deadline"]]), ("other", x[~x["deadline"]])]:
        if len(z) < 100:
            continue
        b, se, G = r02.cluster_ols(z["dp"].to_numpy(float),
                                   [np.ones(len(z)), z["dp_lag"].to_numpy(float)],
                                   z["event_ticker"].to_numpy())
        rows.append({"group": lab, "slope": b[1], "se": se[1], "n_days": len(z), "events": G})
        print(f"{lab:8s}: slope {b[1]:+.3f} (SE {se[1]:.3f}), {len(z):,} market-days, {G:,} events")
    pd.DataFrame(rows).to_csv(OUT / "slow_prices.csv", index=False)


def main(client=None):
    OUT.mkdir(parents=True, exist_ok=True)
    client = client or r02.pull01.Client()
    s = load_markets(client)
    c = daily_prices(s)
    print(f"[prices] {len(c):,} daily prices for {c['ticker'].nunique():,} markets "
          f"({c.loc[c['deadline'], 'ticker'].nunique():,} deadline markets)")
    part_a(c)
    part_b(c)


if __name__ == "__main__":
    main()

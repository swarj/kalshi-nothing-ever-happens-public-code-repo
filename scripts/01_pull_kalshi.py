"""
01_pull_kalshi.py  -  "Nothing ever happens" feasibility check on Kalshi

Question: are Kalshi prices calibrated, and does buying
"No" make money once you condition on price? If low-priced YES contracts win
less often than their price says (favorite-longshot bias), "No" earns a premium.

Steps
  1. Download every settled market (binary, non-combo) from Kalshi's public API
     (~25M markets; cached in data/kalshi/raw/ and streamed, never all in memory).
  2. Keep traded markets (volume >= 100, open >= 2h), sample them, and attach
     event titles and series categories for the sample only.
  3. For a sample of liquid markets, pull daily candlesticks and record the
     YES price 1h, 6h, 1d, 7d and 30d before close (so nothing after the fact leaks in).
  4. Calibration table + plot, and the average return to buying No, by price
     bin, horizon and category. A rough "dramatic event" keyword flag is included
     as a first look at the main research question.

No API key is needed for market data.

Run
    pip install pandas requests matplotlib
    python 01_pull_kalshi.py                      # full run (hours the first time)
    python 01_pull_kalshi.py --max-pages 5 --sample 300   # quick smoke test first

It caches everything under data/kalshi/raw/, so you can stop and re-run.
Outputs go to data/kalshi/out/.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://api.elections.kalshi.com/trade-api/v2"
RAW = Path("data/kalshi/raw")
OUT = Path("data/kalshi/out")

# Price snapshots taken this long before close. Many Kalshi markets (sports,
# hourly crypto/weather) live less than a day, so short horizons are included.
HORIZONS = {"1h": 3600, "6h": 6 * 3600, "1d": 86400, "7d": 7 * 86400, "30d": 30 * 86400}
MIN_LIFETIME_S = 2 * 3600   # skip markets open < 2 hours: no meaningful "before"
MIN_VOLUME = 100            # contracts; drop markets nobody traded
PER_SERIES_CAP = 25         # sample at most this many markets per series
BINS = np.round(np.arange(0, 1.0001, 0.05), 2)

# Kalshi's general taker fee is roughly 0.07 * P * (1 - P) per contract (rounded
# up to the cent per order). Verify against the current fee schedule, and note
# that some series carry a different fee_multiplier.
FEE_RATE = 0.07

# First-pass keyword flag for "YES = something dramatic happens". This is a
# placeholder for a proper, pre-registered classification - check it by hand.
DRAMA = (r"\b(?:resign|resigns|fired|impeach|indict|arrest|war\b|invade|invasion|"
         r"strike|attack|ceasefire|coup|assassinat|shutdown|default|ban\b|banned|"
         r"pardon|tariff|sanction|declare|leave office|out as|step down|nuclear|"
         r"recession|collapse|martial law|withdraw|annex|deport|emergency)")


# ----------------------------------------------------------------- HTTP client
class Client:
    """Polite client: backs off on 429s, then speeds back up after successes."""

    def __init__(self, base: str = BASE, pause: float = 0.15, min_pause: float = 0.1,
                 max_pause: float = 2.0):
        self.base, self.pause, self.s = base, pause, requests.Session()
        self.min_pause, self.max_pause = min_pause, max_pause

    def get(self, path: str, params: dict | None = None) -> dict:
        for attempt in range(8):
            try:
                r = self.s.get(self.base + path, params=params, timeout=30)
            except requests.RequestException as e:
                print(f"[http] {type(e).__name__} on {path}; retry in {2 ** attempt}s")
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                ra = r.headers.get("Retry-After")
                wait = float(ra) if ra and ra.replace(".", "").isdigit() else min(2 ** attempt, 30)
                if r.status_code == 429:
                    self.pause = min(self.pause * 1.5, self.max_pause)
                print(f"[http] {r.status_code} on {path}; retry in {wait}s "
                      f"(pause now {self.pause:.2f}s)")
                time.sleep(wait)
                continue
            r.raise_for_status()
            self.pause = max(self.pause * 0.97, self.min_pause)   # recover slowly
            time.sleep(self.pause)
            return r.json()
        raise requests.HTTPError(f"gave up on {path} after repeated errors")


def paginate(client, path, key, params, max_pages=None, label=""):
    cursor, page = None, 0
    while True:
        p = dict(params)
        if cursor:
            p["cursor"] = cursor
        js = client.get(path, p)
        for row in js.get(key, []) or []:
            yield row
        page += 1
        if page % 20 == 0:
            print(f"[{label}] {page} pages")
        cursor = js.get("cursor")
        if not cursor or (max_pages and page >= max_pages):
            break


MARKET_KEYS = ["ticker", "event_ticker", "market_type", "result", "volume_fp", "volume",
               "close_time", "open_time", "yes_sub_title", "title"]


def slim(rows, keys=MARKET_KEYS):
    """Keep only the fields we use, so millions of markets fit in memory."""
    for r in rows:
        yield {k: r.get(k) for k in keys if k in r}


# ----------------------------------------------------------------- helpers
def to_price(v) -> float:
    """Kalshi prices: '0.5600' dollar strings now; older payloads used cents."""
    if v is None or v == "":
        return np.nan
    x = float(v)
    return x / 100 if x > 1.0 else x


def pick(d: dict | None, *names):
    if not isinstance(d, dict):
        return None
    for n in names:
        if d.get(n) not in (None, ""):
            return d[n]
    return None


def to_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


# ----------------------------------------------------------------- 1-2) metadata
def ensure_listing(client, path: Path, api_path: str, params: dict, max_pages, label):
    """Download a market listing to a .jsonl file once; later runs reuse it."""
    if path.exists():
        print(f"[cache] {path} ({path.stat().st_size / 1e9:.1f} GB)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("w") as f:
        for row in slim(paginate(client, api_path, "markets", params, max_pages, label)):
            f.write(json.dumps(row) + "\n")
    tmp.rename(path)


def stream_markets(paths: list[Path]):
    """Yield one compact record per settled binary market. The two listings can
    overlap slightly at the historical cutoff; traded markets are deduplicated
    later (a set of 25M tickers would cost gigabytes of memory)."""
    for path in paths:
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                t = r.get("ticker")
                if not t:
                    continue
                if (r.get("market_type") or "binary") != "binary":
                    continue
                res = r.get("result")
                if res not in ("yes", "no"):
                    continue
                v = r.get("volume_fp", r.get("volume"))
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    v = 0.0
                yield t, r.get("event_ticker") or "", res == "yes", v, \
                    r.get("open_time"), r.get("close_time"), \
                    ((r.get("title") or "") + " " + (r.get("yes_sub_title") or "")).strip()[:160]


def load_markets(client, max_pages) -> pd.DataFrame:
    """Stream the cached listings; keep only traded markets in memory."""
    params = {"limit": 1000, "mve_filter": "exclude"}
    hist, live = RAW / "markets_historical.jsonl", RAW / "markets_settled.jsonl"
    ensure_listing(client, hist, "/historical/markets", params, max_pages, "historical markets")
    ensure_listing(client, live, "/markets", {**params, "status": "settled"}, max_pages,
                   "settled markets")

    by_series: dict[str, list] = {}     # series -> [n, n_yes, n_traded]
    keep = {k: [] for k in ["ticker", "event_ticker", "yes", "volume", "open_time",
                            "close_time", "market_text"]}
    n = 0
    for t, ev, yes, vol, ot, ct, text in stream_markets([hist, live]):
        n += 1
        ser = (ev or t).split("-")[0]
        agg = by_series.setdefault(ser, [0, 0, 0])
        agg[0] += 1
        agg[1] += yes
        if vol >= MIN_VOLUME and ct:
            agg[2] += 1
            for k, v in zip(keep, (t, ev, yes, vol, ot, ct, text)):
                keep[k].append(v)
        if n % 2_000_000 == 0:
            print(f"[markets] read {n:,} settled binary markets, kept {len(keep['ticker']):,}")
    print(f"[markets] {n:,} binary markets settled yes/no; "
          f"{len(keep['ticker']):,} with volume >= {MIN_VOLUME}")

    s = pd.DataFrame([(k, *v) for k, v in by_series.items()],
                     columns=["series_ticker", "n_markets", "n_yes", "n_traded"])
    s["yes_rate"] = s["n_yes"] / s["n_markets"]
    OUT.mkdir(parents=True, exist_ok=True)
    s.sort_values("n_markets", ascending=False).to_csv(OUT / "series_summary.csv", index=False)
    print(f"[out] {OUT / 'series_summary.csv'} ({len(s):,} series)")
    print(f"[markets] overall YES rate {s['n_yes'].sum() / max(n, 1):.1%}")

    df = pd.DataFrame(keep).drop_duplicates("ticker")
    del keep
    df["series_ticker"] = df["event_ticker"].where(df["event_ticker"] != "", df["ticker"]) \
        .str.split("-").str[0]
    df["yes"] = df["yes"].astype(int)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True, errors="coerce", format="mixed")
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True, errors="coerce", format="mixed")
    df["lifetime_h"] = (df["close_time"] - df["open_time"]).dt.total_seconds() / 3600
    return df


def load_events(client, event_tickers) -> pd.DataFrame:
    """Event titles for the sampled markets only (batched, cached)."""
    path = RAW / "events_sampled.jsonl"
    have = {}
    if path.exists():
        for l in path.open():
            r = json.loads(l)
            have[r["event_ticker"]] = r
    todo = [e for e in dict.fromkeys(event_tickers) if e and e not in have]
    print(f"[events] {len(have):,} cached, fetching {len(todo):,}")

    def record(e, ev):
        return {"event_ticker": e, "event_title": (ev or {}).get("title"),
                "event_sub_title": (ev or {}).get("sub_title"),
                "mutually_exclusive": (ev or {}).get("mutually_exclusive")}

    with path.open("a") as f:
        for i in range(0, len(todo), 50):
            batch = todo[i:i + 50]
            got = {}
            try:
                js = client.get("/events", {"tickers": ",".join(batch), "limit": 200})
                got = {ev.get("event_ticker"): ev for ev in js.get("events", []) or []}
            except requests.HTTPError:
                pass
            for e in batch:
                ev = got.get(e)
                if ev is None:   # batch lookup missed it; ask for it on its own
                    try:
                        ev = client.get(f"/events/{e}").get("event")
                    except requests.HTTPError:
                        ev = None
                r = record(e, ev)
                f.write(json.dumps(r) + "\n")
                have[e] = r
            if (i // 50 + 1) % 20 == 0:
                print(f"[events] {min(i + 50, len(todo)):,}/{len(todo):,}")
    return pd.DataFrame(have.values()) if have else pd.DataFrame(
        columns=["event_ticker", "event_title", "event_sub_title", "mutually_exclusive"])


def load_series(client, tickers) -> pd.DataFrame:
    path = RAW / "series.jsonl"
    have = {}
    if path.exists():
        for l in path.open():
            r = json.loads(l)
            have[r["ticker"]] = r
    todo = [t for t in tickers if t and t not in have]
    print(f"[series] {len(have):,} cached, fetching {len(todo):,}")
    with path.open("a") as f:
        for i, t in enumerate(todo):
            try:
                s = client.get(f"/series/{t}").get("series", {})
            except requests.HTTPError:
                s = {}
            r = {"ticker": t, "category": s.get("category"),
                 "series_title": s.get("title"), "frequency": s.get("frequency"),
                 "fee_multiplier": s.get("fee_multiplier")}
            f.write(json.dumps(r) + "\n")
            have[t] = r
            if (i + 1) % 200 == 0:
                print(f"[series] {i + 1:,}/{len(todo):,}")
    return pd.DataFrame(have.values()).rename(columns={"ticker": "series_ticker"})


# ----------------------------------------------------------------- 3) prices
def candle_row(c: dict) -> dict:
    ts = to_float(c.get("end_period_ts"))
    if ts > 1e12:
        ts /= 1000
    bid = to_price(pick(c.get("yes_bid"), "close_dollars", "close"))
    ask = to_price(pick(c.get("yes_ask"), "close_dollars", "close"))
    trade = to_price(pick(c.get("price"), "close_dollars", "close"))
    return {"ts": ts, "yes_bid": bid, "yes_ask": ask, "trade": trade,
            "trade_mean": to_price(pick(c.get("price"), "mean_dollars", "mean")),
            "volume": to_float(pick(c, "volume_fp", "volume")),
            "open_interest": to_float(pick(c, "open_interest_fp", "open_interest"))}


DEBUG_LEFT = [5]   # dump the first few raw candlestick responses for checking


def _get_candles(client, m, cutoff, start, end, interval) -> list[dict]:
    params = {"start_ts": int(start), "end_ts": int(end), "period_interval": interval}
    historical = cutoff is None or m["close_time"] <= cutoff
    paths = ([f"/historical/markets/{m['ticker']}/candlesticks"] if historical else []) + \
            [f"/series/{m['series_ticker']}/markets/{m['ticker']}/candlesticks"]
    if historical and cutoff is not None:
        paths = paths[:1]
    for p in paths:
        try:
            js = client.get(p, params)
        except requests.HTTPError as e:
            print(f"[candles] {p}: {e.response.status_code if e.response is not None else e}")
            continue
        raw = js.get("candlesticks", []) or []
        if DEBUG_LEFT[0] > 0:
            DEBUG_LEFT[0] -= 1
            RAW.mkdir(parents=True, exist_ok=True)
            with (RAW / "debug_candles.jsonl").open("a") as f:
                f.write(json.dumps({"path": p, "params": params, "n": len(raw),
                                    "first": raw[:2], "last": raw[-2:]}) + "\n")
        if raw:
            return [{**candle_row(c), "interval": interval} for c in raw]
    return []


def fetch_candles(client, m: pd.Series, cutoff) -> list[dict]:
    """Hourly candles for the last 2 days, plus daily candles over the market's
    whole life (capped at 400 days) so the full price path is kept."""
    end = m["close_time"].timestamp()
    opened = m["open_time"].timestamp() if pd.notna(m["open_time"]) else end - 40 * 86400
    rows = _get_candles(client, m, cutoff, max(opened, end - 49 * 3600), end, 60)
    if end - opened > 1.5 * 86400:
        rows += _get_candles(client, m, cutoff, max(opened, end - 400 * 86400), end, 1440)
    return rows


def prices_at_horizons(candles: list[dict], close: pd.Timestamp,
                       opened: pd.Timestamp | None = None) -> dict:
    out = {}
    c = pd.DataFrame(candles)
    for lab, sec in HORIZONS.items():
        out.update({f"p_{lab}": np.nan, f"bid_{lab}": np.nan, f"ask_{lab}": np.nan})
        t = close.timestamp() - sec
        if c.empty or (opened is not None and pd.notna(opened) and opened.timestamp() > t):
            continue
        before = c[c["ts"] <= t].sort_values("ts")
        if before.empty:
            continue
        r = before.iloc[-1]
        mid = (r["yes_bid"] + r["yes_ask"]) / 2 if pd.notna(r["yes_bid"]) and pd.notna(r["yes_ask"]) else np.nan
        # Quotes of 0/1 mean an empty side of the book; fall back to last trade
        if not (0 < mid < 1):
            mid = r["trade"] if pd.notna(r["trade"]) and 0 < r["trade"] < 1 else np.nan
        out.update({f"p_{lab}": mid, f"bid_{lab}": r["yes_bid"], f"ask_{lab}": r["yes_ask"]})
    return out


def load_prices(client, sample: pd.DataFrame, cutoff) -> pd.DataFrame:
    path = RAW / "horizon_prices_v3.jsonl"   # v3 also stores full candle paths
    have = {}
    if path.exists():
        for l in path.open():
            r = json.loads(l)
            have[r["ticker"]] = r
    todo = sample[~sample["ticker"].isin(have)]
    print(f"[candles] {len(have):,} cached, fetching {len(todo):,} "
          f"(~{len(todo) * client.pause / 60:.0f}+ min)")
    with path.open("a") as f:
        for i, (_, m) in enumerate(todo.iterrows()):
            candles = fetch_candles(client, m, cutoff)
            r = {"ticker": m["ticker"],
                 **prices_at_horizons(candles, m["close_time"], m["open_time"])}
            r = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
            r["candles"] = [{k: (None if isinstance(v, float) and np.isnan(v) else v)
                             for k, v in c.items()} for c in candles]
            f.write(json.dumps(r) + "\n")
            have[m["ticker"]] = r
            if (i + 1) % 250 == 0:
                print(f"[candles] {i + 1:,}/{len(todo):,}")
    save_candle_paths(have, sample)
    return pd.DataFrame([{k: v for k, v in r.items() if k != "candles"}
                         for r in have.values()])


def save_candle_paths(have: dict, sample: pd.DataFrame) -> None:
    """Long-format file of every downloaded candle, for the inertia analysis."""
    rows = [{"ticker": t, **c} for t, r in have.items() for c in r.get("candles", [])]
    if not rows:
        return
    c = pd.DataFrame(rows)
    c["time"] = pd.to_datetime(c["ts"], unit="s", utc=True)
    meta = sample[["ticker", "event_ticker", "open_time", "close_time", "result"]]
    c = c.merge(meta, on="ticker", how="left")
    c["hours_to_close"] = (c["close_time"] - c["time"]).dt.total_seconds() / 3600
    cols = ["ticker", "event_ticker", "interval", "time", "hours_to_close", "yes_bid",
            "yes_ask", "trade", "trade_mean", "volume", "open_interest", "open_time",
            "close_time", "result"]
    OUT.mkdir(parents=True, exist_ok=True)
    c[cols].sort_values(["ticker", "interval", "time"]).to_csv(
        OUT / "candle_paths.csv.gz", index=False)
    print(f"[out] {OUT / 'candle_paths.csv.gz'} ({len(c):,} candles, "
          f"{c['ticker'].nunique():,} markets)")


# ----------------------------------------------------------------- 4) analysis
def analyse(df: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, rets = [], []
    for h in HORIZONS:
        d = df[df[f"p_{h}"].between(0.01, 0.99)].copy()
        if len(d) < 30:
            print(f"[analyse] horizon {h}: only {len(d)} markets with a price; skipped")
            continue
        p = d[f"p_{h}"]
        d["bin"] = pd.cut(p, BINS, include_lowest=True)
        cal = (d.groupby("bin", observed=True)
                .agg(n=("yes", "size"), n_events=("event_ticker", "nunique"),
                     mean_price=(f"p_{h}", "mean"), yes_rate=("yes", "mean"))
                .reset_index())
        cal["se"] = np.sqrt(cal["yes_rate"] * (1 - cal["yes_rate"]) / cal["n"])
        cal["gap"] = cal["yes_rate"] - cal["mean_price"]
        cal["horizon"] = h
        rows.append(cal)

        # Return per $1 to buying NO: pay (1 - p), receive 1 if NO.
        no_cost_mid = 1 - p
        ask_no = 1 - d[f"bid_{h}"]
        no_cost_ask = ask_no.where(ask_no.between(0.01, 0.99), no_cost_mid)
        fee = FEE_RATE * no_cost_ask * (1 - no_cost_ask)
        d["ret_no_mid"] = (1 - d["yes"]) / no_cost_mid - 1
        d["ret_no_ask_fee"] = (1 - d["yes"]) / (no_cost_ask + fee) - 1
        d["horizon"] = h
        d["p_h"] = p
        rets.append(d)

    if not rows:
        print("\n[analyse] No horizon had enough priced markets. Check "
              f"{RAW / 'debug_candles.jsonl'} for the raw responses.")
        return
    cal = pd.concat(rows)
    cal["horizon"] = pd.Categorical(cal["horizon"], categories=list(HORIZONS), ordered=True)
    cal = cal.sort_values(["horizon", "mean_price"])
    cal.to_csv(OUT / "calibration.csv", index=False)
    print("\n=== Calibration: realized YES rate vs price (gap < 0 at low prices = longshot bias) ===")
    print(cal[["horizon", "bin", "n", "n_events", "mean_price", "yes_rate", "gap", "se"]]
          .round(3).to_string(index=False))

    r = pd.concat(rets)
    r["horizon"] = pd.Categorical(r["horizon"], categories=list(HORIZONS), ordered=True)
    r[["ticker", "event_ticker", "category", "drama", "horizon", "volume", "yes",
       "p_h", "ret_no_mid", "ret_no_ask_fee"]].to_csv(OUT / "market_returns.csv", index=False)

    def summ(g):
        # event-level means first, so one event with 40 strikes doesn't dominate
        ev = g.groupby("event_ticker")[["ret_no_mid", "ret_no_ask_fee"]].mean()
        return pd.Series({"n_markets": len(g), "n_events": len(ev),
                          "no_wins": 1 - g["yes"].mean(),
                          "ret_no_mid": g["ret_no_mid"].mean(),
                          "ret_no_ask_fee": g["ret_no_ask_fee"].mean(),
                          "ret_no_event_wtd": ev["ret_no_ask_fee"].mean(),
                          "event_se": ev["ret_no_ask_fee"].std() / np.sqrt(max(len(ev), 1))})

    r["yes_price_bin"] = pd.cut(r["p_h"], [0, 0.1, 0.25, 0.5, 0.75, 1.0], include_lowest=True)
    for name, keys in [("overall", ["horizon"]),
                       ("by_price", ["horizon", "yes_price_bin"]),
                       ("by_category", ["horizon", "category"]),
                       ("by_drama", ["horizon", "drama"])]:
        t = r.groupby(keys, observed=True, dropna=False).apply(summ, include_groups=False).reset_index()
        t.to_csv(OUT / f"no_returns_{name}.csv", index=False)
        print(f"\n=== Return per $1 from buying NO: {name} ===")
        print(t.round(3).to_string(index=False))

    # Drama vs not, holding price fixed (the core question, very rough)
    d1 = r[r["horizon"] == "1d"].copy()
    if len(d1) and d1["drama"].nunique() > 1:
        d1["bin"] = pd.cut(d1["p_h"], [0, 0.1, 0.25, 0.5, 0.75, 1.0], include_lowest=True)
        t = (d1.groupby(["bin", "drama"], observed=True)
               .agg(n=("yes", "size"), mean_price=("p_h", "mean"), yes_rate=("yes", "mean"))
               .reset_index())
        t["gap"] = t["yes_rate"] - t["mean_price"]
        t.to_csv(OUT / "drama_vs_price_1d.csv", index=False)
        print("\n=== 1 day out: is YES on 'dramatic' markets more overpriced at the same price? ===")
        print(t.round(3).to_string(index=False))

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.plot([0, 1], [0, 1], color="gray", lw=1, ls="--", label="perfect calibration")
        for h, g in cal.groupby("horizon"):
            ax.errorbar(g["mean_price"], g["yes_rate"], yerr=1.96 * g["se"],
                        marker="o", ms=4, lw=1.2, capsize=2, label=f"{h} before close")
        ax.set_xlabel("YES price")
        ax.set_ylabel("Share that resolved YES")
        ax.set_title("Kalshi calibration")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "calibration.png", dpi=150)
        print(f"\n[plot] {OUT / 'calibration.png'}")
    except ImportError:
        print("[plot] matplotlib not installed; skipping")


# ----------------------------------------------------------------- main
def main(client=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pages", type=int, default=None,
                    help="limit pages per listing (for a quick test)")
    ap.add_argument("--sample", type=int, default=6000,
                    help="markets to pull candlesticks for")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    client = client or Client()

    m = load_markets(client, args.max_pages)
    print("\n=== How long were traded markets open? (hours) ===")
    print(m["lifetime_h"].describe(percentiles=[.1, .25, .5, .75, .9]).round(1).to_string())

    # Sample traded markets, capped per series so hourly crypto/weather/sports
    # ladders don't swamp everything else.
    liquid = m[m["close_time"].notna() & ~(m["lifetime_h"] < MIN_LIFETIME_S / 3600)]
    capped = (liquid.sample(frac=1, random_state=args.seed)
                    .groupby("series_ticker", group_keys=False).head(PER_SERIES_CAP))
    sample = capped.sample(min(args.sample, len(capped)), random_state=args.seed).copy()
    print(f"\n[sample] {len(liquid):,} liquid markets -> {len(capped):,} after per-series cap "
          f"-> {len(sample):,} sampled")
    del m, liquid, capped

    # Metadata for the sample only
    s = load_series(client, sample["series_ticker"].unique())
    sample = sample.merge(s, on="series_ticker", how="left")
    ev = load_events(client, sample["event_ticker"].tolist())
    sample = sample.merge(ev, on="event_ticker", how="left")
    sample["category"] = sample["category"].fillna("(unknown)")
    sample["text"] = (sample["event_title"].fillna("") + " " +
                      sample["market_text"].fillna("")).str.strip()
    sample["drama"] = sample["text"].str.contains(DRAMA, flags=re.IGNORECASE, regex=True)
    sample["result"] = np.where(sample["yes"] == 1, "yes", "no")

    cols = ["ticker", "event_ticker", "series_ticker", "category", "text", "drama",
            "mutually_exclusive", "open_time", "close_time", "lifetime_h", "volume", "result"]
    sample[cols].to_csv(OUT / "sampled_markets.csv", index=False)
    print(f"[out] {OUT / 'sampled_markets.csv'} ({len(sample):,} markets)")
    print("\n=== Sampled markets by category ===")
    print(sample.groupby("category").agg(n=("yes", "size"), yes_rate=("yes", "mean"),
                                         median_volume=("volume", "median"),
                                         median_lifetime_h=("lifetime_h", "median"),
                                         drama_share=("drama", "mean"))
          .sort_values("n", ascending=False).round(3).to_string())

    try:
        cut = client.get("/historical/cutoff").get("market_settled_ts")
        cutoff = pd.to_datetime(cut, utc=True) if cut else None
    except requests.HTTPError:
        cutoff = None
    prices = load_prices(client, sample, cutoff)
    df = sample.merge(prices, on="ticker", how="inner")
    got = {h: int(df[f"p_{h}"].notna().sum()) for h in HORIZONS}
    print("[candles] markets with a usable price, by horizon:", got)
    analyse(df)


if __name__ == "__main__":
    main()

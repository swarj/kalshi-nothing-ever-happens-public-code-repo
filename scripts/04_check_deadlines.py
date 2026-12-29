"""
04_check_deadlines.py  -  were the "closed early" markets really closed early?

Script 02 rebuilds each market's scheduled close and drops markets that had
already closed by the snapshot time. Some deadlines may be rebuilt wrongly
(payrolls and Altria shipments looked suspicious). If a market that resolved
YES is wrongly marked as closing early, it gets dropped and YES looks overpriced.

Direct check, using sibling markets in the same event (e.g. the other strikes
of a payrolls ladder). Siblings that resolved NO cannot have closed early, so
their close time is the event's real deadline:
  - "genuine":  the YES market closed well before its NO siblings (it really
                resolved early, e.g. a snowfall total was reached)
  - "misdated": it closed at the same time as its NO siblings, so it did not
                close early at all; our rebuilt deadline was wrong
  - "no NO sibling": cannot be checked this way (e.g. one-market events)

Markets the sibling test can't settle get a second pass from their wording
(e.g. "before Dec 13" or "how high will X get" can resolve early; a game winner,
election or earnings figure cannot). Date-ladder markets whose NO sibling had an
earlier deadline are genuine early closers.

Then it re-runs the main results twice, as bounds:
  - "checked":      misdated markets corrected (deadline = actual close); the
                    still-uncertain ones keep the rebuilt deadline
  - "conservative": also treats the still-uncertain ones as NOT closing early.
                    This leans the other way (toward YES looking underpriced),
                    so if a result survives both, rebuilt deadlines don't drive it.

No downloads: siblings come from the market listings saved by script 01
(reading them takes a few minutes).

Run (same folder as 01-03):   python3 04_check_deadlines.py
Outputs: data/kalshi/out/deadline_check/ and data/kalshi/out/rescored_checked*/
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("rescore02", HERE / "02_rescore_kalshi.py")
r02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r02)
pull01 = r02.pull01

OUT = r02.OUT0 / "deadline_check"
TOL = pd.Timedelta(hours=1)

# Second pass for markets the sibling test can't settle (read from a manual
# review of early_closers.csv). Wording that implies YES can happen early:
MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
CAN_CLOSE_EARLY = (
    rf"\b(?:before|by)\s+(?:{MON}|\d|20\d\d|week|round|the 20\d\d|election day|the midterms)|"
    rf"\bthis year\b|\bin (?:{MON})\b|\bin 20\d\d\b|\bfirst (?:snow|100 days)\b|\bopen before\b|"
    r"\bhow (?:high|low)\b|\bmax(?:imum)?\b|\bmin(?:imum)?\b|\breach\b|\bhit\b|snowfall|"
    r"\brain in\b|\bsnow in\b|#1|\bwill .{0,40} say\b|both teams to score|\bbtts\b|"
    r"\bduring (?:the )?20\d\d-\d\d .{0,30}season\b|\bthis season\b|\bin a single game\b|"
    r"\bat least \d+ .{0,40}(?:during|before)\b|\bcomplete\b|\bannounce\b|\bdeclare\b")
# One-shot outcomes that are only known at the scheduled time:
ONE_SHOT_CATS = {"Elections", "Financials", "Economics"}
ONE_SHOT_TEXT = r"\bwinner\b|\bwins\b|\bwin the\b|\bnominee\b|\bvote for\b|\breport\b|\bin q[1-4]\b"


def final_verdict(row) -> str:
    v = row["verdict"]
    if v in ("genuine", "misdated"):
        return v
    if v == "sibling closed earlier":
        # date ladders: the NO sibling had an EARLIER deadline (e.g. "open before
        # Dec 6" vs "before Dec 13"), so this market really did resolve early
        return "genuine"
    text = str(row["text"])
    if row["category"] in ONE_SHOT_CATS or (
            re.search(ONE_SHOT_TEXT, text, re.I) and not re.search(CAN_CLOSE_EARLY, text, re.I)):
        return "misdated"
    if re.search(CAN_CLOSE_EARLY, text, re.I):
        return "genuine"
    return "uncertain"


def load_siblings(events: set[str]) -> pd.DataFrame:
    rows = []
    for path in [pull01.RAW / "markets_historical.jsonl", pull01.RAW / "markets_settled.jsonl"]:
        print(f"[siblings] scanning {path} ...")
        with path.open() as f:
            for line in f:
                # cheap pre-filter before parsing JSON
                i = line.find('"event_ticker": "')
                if i < 0:
                    continue
                ev = line[i + 17: line.find('"', i + 17)]
                if ev not in events:
                    continue
                r = json.loads(line)
                rows.append({"ticker": r.get("ticker"), "event_ticker": ev,
                             "result": r.get("result"), "close_time": r.get("close_time")})
    sib = pd.DataFrame(rows).drop_duplicates("ticker")
    sib["close_time"] = pd.to_datetime(sib["close_time"], utc=True, errors="coerce", format="mixed")
    print(f"[siblings] {len(sib):,} markets in {sib['event_ticker'].nunique():,} events")
    return sib


def main(client=None):
    OUT.mkdir(parents=True, exist_ok=True)
    client = client or pull01.Client()
    s = pd.read_csv(r02.OUT0 / "sampled_markets.csv")
    s["yes"] = (s["result"] == "yes").astype(int)
    s["deadline"] = (~s["category"].isin(r02.EXCL_CATS)
                     & s["text"].str.contains(r02.DEADLINE, case=False, regex=True)
                     & ~s["text"].str.contains(r02.NUMERIC, case=False, regex=True))
    if "mutually_exclusive" not in s:
        s["mutually_exclusive"] = np.nan
    t = r02.fetch_schedule(client, s["ticker"].tolist())      # cached by script 02
    s = s.drop(columns=["open_time", "close_time"]).merge(
        t[["ticker", "open_time", "close_time"]], on="ticker", how="left")
    s["sched"] = s["ticker"].map(r02.choose_schedule(t, s)).astype("datetime64[ns, UTC]")
    s["close_time"] = s["close_time"].astype("datetime64[ns, UTC]")
    s["early"] = s["sched"] > s["close_time"] + TOL
    e = s[s["early"]].copy()
    print(f"\n[check] {len(e):,} sampled markets marked as closing early "
          f"(YES rate {e['yes'].mean():.0%})")

    sib = load_siblings(set(e["event_ticker"]))
    sib = sib[~sib["ticker"].isin(e["ticker"])]
    no_close = sib[sib["result"] == "no"].groupby("event_ticker")["close_time"].max()
    e["sibling_no_close"] = e["event_ticker"].map(no_close)
    gap = e["sibling_no_close"] - e["close_time"]
    e["verdict"] = np.select(
        [e["sibling_no_close"].isna(), gap > TOL, gap.abs() <= TOL],
        ["no NO sibling", "genuine", "misdated"], default="sibling closed earlier")

    e["verdict_final"] = e.apply(final_verdict, axis=1)
    print("\n=== Verdict for markets marked as closing early ===")
    print(pd.crosstab(e["verdict"], e["result"], margins=True).to_string())
    print("\n=== Final verdict (sibling test + wording rules for the rest) ===")
    print(pd.crosstab([e["verdict"], e["verdict_final"]], e["result"]).to_string())
    print("\n=== Verdict by category ===")
    print(pd.crosstab(e["category"], e["verdict"]).to_string())
    cols = ["ticker", "category", "result", "verdict", "verdict_final", "close_time", "sched",
            "sibling_no_close", "deadline", "text"]
    e[cols].sort_values(["verdict", "category"]).to_csv(OUT / "early_closers.csv", index=False)
    print(f"[out] {OUT / 'early_closers.csv'}")

    # ------------------------------------------------------------ re-run
    c = pd.read_csv(r02.OUT0 / "candle_paths.csv.gz",
                    usecols=["ticker", "interval", "time", "yes_bid", "yes_ask", "trade", "volume"])
    c["time"] = pd.to_datetime(c["time"], utc=True, format="mixed")
    fix = e.set_index("ticker")["verdict_final"]
    s["verdict"] = s["ticker"].map(fix).fillna("not early")
    print("\n=== Final verdicts among all sampled markets ===")
    print(s["verdict"].value_counts().to_string())
    keep = ["ticker", "event_ticker", "category", "deadline", "drama", "yes", "mutually_exclusive"]

    for name, desc, reset in [
            ("rescored_checked", "misdated deadlines corrected", ["misdated"]),
            ("rescored_conservative", "misdated AND still-uncertain treated as not closing early",
             ["misdated", "uncertain"])]:
        s2 = s.copy()
        m = s2["verdict"].isin(reset)
        s2["sched"] = (s2["close_time"].where(m, s2["sched"])
                       .astype("datetime64[ns, UTC]"))
        r02.OUT = r02.OUT0 / name
        r02.OUT.mkdir(parents=True, exist_ok=True)
        print(f"\n\n################ RE-RUN: {desc} ({len(s2):,} markets) -> {r02.OUT}")
        prices = r02.rescore(c, s2)
        d = prices.merge(s2[keep], on="ticker")
        r02.analyse(d)


if __name__ == "__main__":
    main()

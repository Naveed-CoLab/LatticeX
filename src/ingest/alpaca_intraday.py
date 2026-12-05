"""Intraday volatility from Alpaca's 5-minute bars, one row per stock per trading day (for the price-range model).

    python -m src.ingest.alpaca_intraday --probe          three stocks, last week: checks the keys, saves nothing
    python -m src.ingest.alpaca_intraday                  every index member since 2016, plus the market funds
    python -m src.ingest.alpaca_intraday --combine        check against our closes, write data/clean/intraday_rv.parquet

Why: the ranges are as wide as each stock's expected volatility, and volatility measured inside the day from
5-minute returns ("realized volatility") forecasts next week's and next month's volatility better than measures
from daily closes (Andersen, Bollerslev, Diebold & Labys 2003; Corsi 2009, the HAR model). The test that decides
whether it goes into the range model is written down before it is run (docs/decisions.md).

What is kept: not the bars (about 100 million rows), only what the range model can use, per stock and day, from
the regular session 9:30-16:00 New York time:
  n         number of 5-minute bars with trades
  rv        realized variance: sum of squared 5-minute log returns (the first one from the 9:30 bar's open)
  rv_up     ... of the positive returns only, rv_down of the negative ones (realized semivariances)
  bv        bipower variation, (pi/2) x sum |r_i| |r_i-1|: the part of rv that is not jumps
  open, high, low, close, volume   the session's own, from the bars (unadjusted, as traded)

Data: Alpaca market data, free plan (docs.alpaca.markets, "About Market Data API"): history since 2016 from all
US exchanges (SIP feed), anything older than 15 minutes, 200 requests a minute; this script keeps under 180.
Needs ALPACA_API_KEY and ALPACA_API_SECRET in .env (the same keys as the news download and the live prices).

Each finished stock-year is saved in data/raw/intraday/<ticker>/<year>.parquet; stop with Ctrl+C and run the
same command to continue (finished years are skipped, the current year is fetched again). Expect 2-4 hours for
the first run (about 30,000 requests).

Alpaca keys bars by symbol. A symbol can belong to another company in other years (a symbol reused after a
takeover), so --combine compares every day's last 5-minute close with our own closing price for that stock and
day and keeps only the days that agree within 2%; a stock that disagrees on more than a fifth of its days is
left out entirely and named.
"""
import argparse
import json
import math
import threading
import time
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

from src.config import ROOT, path, secret

# newer numpy warns about pandas' own date arithmetic ("generic" timedelta unit); harmless, and it would print once
# per stock-year during the download
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*generic.*unit.*")

URL = "https://data.alpaca.markets/v2/stocks/bars"
FIRST = "2016-01-01"                  # the free plan's history starts in 2016
MAX_PER_MIN = 180                     # the plan allows 200
WORKERS = 3
COLS = ["date", "ticker", "n", "rv", "rv_up", "rv_down", "bv", "open", "high", "low", "close", "volume"]
NY = "America/New_York"


class Limiter:
    """At most `n` requests in any 60 seconds, shared by every thread; waits instead of refusing."""

    def __init__(self, n: int = MAX_PER_MIN):
        self.n, self.calls, self.lock = n, deque(), threading.Lock()

    def wait(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                while self.calls and now - self.calls[0] > 60:
                    self.calls.popleft()
                if len(self.calls) < self.n:
                    self.calls.append(now)
                    return
            time.sleep(0.25)


LIMIT = Limiter()


def _get(params: dict) -> dict:
    headers = {"APCA-API-KEY-ID": secret("ALPACA_API_KEY"), "APCA-API-SECRET-KEY": secret("ALPACA_API_SECRET"),
               "accept": "application/json"}
    for attempt in range(8):
        LIMIT.wait()
        try:
            r = requests.get(URL, params=params, headers=headers, timeout=60)
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 429:                                   # per-minute limit: wait until it resets
            reset = int(r.headers.get("X-RateLimit-Reset", "0") or 0)
            time.sleep(min(65, max(2, reset - time.time() + 1)))
            continue
        if r.status_code in (401, 403):
            raise SystemExit(f"Alpaca refused the keys (HTTP {r.status_code}). Check ALPACA_API_KEY and ALPACA_API_SECRET "
                             "in .env.")
        if r.status_code >= 500:
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code in (400, 404, 422):                       # a symbol Alpaca does not know: no bars
            return {"bars": {}}
        r.raise_for_status()
        return r.json()
    raise SystemExit("Alpaca did not answer after several tries. Run the same command again: finished years are kept.")


def daily_measures(bars: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """bars: t (UTC time stamp, start of the 5-minute bar), o, h, l, c, v, any sessions. -> one row per New York
    trading day with the regular-session measures (COLS)."""
    if bars is None or bars.empty:
        return pd.DataFrame(columns=COLS)
    b = bars.copy()
    ts = pd.to_datetime(b["t"], utc=True).dt.tz_convert(NY)
    mins = ts.dt.hour * 60 + ts.dt.minute
    b = b[(mins >= 9 * 60 + 30) & (mins < 16 * 60)].assign(date=ts.dt.tz_localize(None).dt.normalize())
    b = b[(b["c"] > 0) & (b["o"] > 0)].sort_values("t")
    if b.empty:
        return pd.DataFrame(columns=COLS)
    prev = b.groupby("date")["c"].shift(1)
    r = np.log(b["c"] / prev.fillna(b["o"]))                         # first bar of the day: open to close
    b = b.assign(r=r, r2=r * r, up=np.where(r > 0, r * r, 0.0), dn=np.where(r < 0, r * r, 0.0),
                 bvt=(r.abs() * r.abs().groupby(b["date"]).shift(1)).fillna(0.0))
    g = b.groupby("date")
    out = pd.DataFrame({"n": g.size(), "rv": g["r2"].sum(), "rv_up": g["up"].sum(), "rv_down": g["dn"].sum(),
                        "bv": g["bvt"].sum() * math.pi / 2, "open": g["o"].first(), "high": g["h"].max(),
                        "low": g["l"].min(), "close": g["c"].last(), "volume": g["v"].sum()}).reset_index()
    out.insert(1, "ticker", ticker)
    return out[COLS]


def _bars(symbol: str, start: pd.Timestamp, end: pd.Timestamp, asof: str | None = None) -> pd.DataFrame:
    params = {"symbols": symbol, "timeframe": "5Min", "start": f"{start:%Y-%m-%dT%H:%M:%SZ}",
              "end": f"{end:%Y-%m-%dT%H:%M:%SZ}", "feed": "sip", "adjustment": "raw", "limit": 10000}
    if asof:
        params["asof"] = asof
    rows, token = [], None
    while True:
        j = _get({**params, **({"page_token": token} if token else {})})
        rows += (j.get("bars") or {}).get(symbol) or []
        token = j.get("next_page_token")
        if not token:
            break
    return pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "n", "vw"])[["t", "o", "h", "l", "c", "v"]] \
        if rows else pd.DataFrame(columns=["t", "o", "h", "l", "c", "v"])


def tickers(first: str = FIRST) -> dict:
    """{ticker: last day it was in the universe (None = still in)} for every stock and fund in the universe at
    any time since `first`."""
    u = pd.read_csv(ROOT / "config" / "universe.csv", parse_dates=["start", "end"])
    u["ticker"] = u["ticker"].astype(str).str.upper().str.strip()
    u = u[u["end"].isna() | (u["end"] >= first)]
    last = u.groupby("ticker")["end"].agg(lambda s: None if s.isna().any() else s.max())
    return {t: (None if e is None or pd.isna(e) else pd.Timestamp(e)) for t, e in last.items()}


def _year(ticker: str, year: int, until, out) -> tuple:
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    start = pd.Timestamp(f"{year}-01-01")
    end = min(pd.Timestamp(f"{year + 1}-01-01"), now - pd.Timedelta(minutes=20))
    sym = ticker.replace("-", ".")                                   # Alpaca writes BRK.B, we write BRK-B
    bars = _bars(sym, start, end)
    if bars.empty and until is not None:                             # a symbol that is gone: map it as of its last day
        bars = _bars(sym, start, end, asof=f"{until:%Y-%m-%d}")
    d = daily_measures(bars, ticker)
    f = out / ticker / f"{year}.parquet"
    f.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(f, index=False)
    return ticker, year, len(d)


def download(first: str = FIRST, workers: int = WORKERS, only: list | None = None) -> None:
    out = path("raw") / "intraday"
    out.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now()
    names = tickers(first)
    if only:
        names = {t: names.get(t) for t in only}
    jobs = []
    for t, until in sorted(names.items()):
        last_year = min(now.year, until.year) if until is not None else now.year
        for y in range(pd.Timestamp(first).year, last_year + 1):
            f = out / t / f"{y}.parquet"
            if f.exists() and y < now.year:
                continue
            jobs.append((t, y, until))
    print(f"{len(names)} stocks and funds, {len(jobs)} stock-years to fetch, {workers} at a time "
          f"(about {len(jobs) * 5 / MAX_PER_MIN / 60:.1f} hours at the free plan's rate). Each finished year is saved; "
          f"stop with Ctrl+C and run the same command to continue.", flush=True)
    t0, done, empty = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_year, t, y, until, out) for t, y, until in jobs]
        try:
            for fut in as_completed(futs):
                t, y, n = fut.result()
                done += 1
                empty += n == 0
                if done % 25 == 0 or done == len(jobs):
                    left = (time.time() - t0) / done * (len(jobs) - done)
                    print(f"[{done}/{len(jobs)}] last: {t} {y}, {n} days  [{(time.time() - t0) / 60:.0f} min, about "
                          f"{left / 60:.0f} min left; {empty} stock-years with no bars]", flush=True)
        except KeyboardInterrupt:
            for f in futs:
                f.cancel()
            raise
    print("Download finished. Next: python -m src.ingest.alpaca_intraday --combine")


def combine(tolerance: float = 0.02, max_bad: float = 0.2) -> pd.DataFrame:
    files = sorted((path("raw") / "intraday").glob("*/*.parquet"))
    if not files:
        raise SystemExit("Nothing downloaded yet. Run: python -m src.ingest.alpaca_intraday")
    df = pd.concat([pd.read_parquet(f) for f in files if f.stat().st_size], ignore_index=True)
    df = df.dropna(subset=["rv"]).drop_duplicates(["date", "ticker"], keep="last")
    report = {}
    px_f = path("clean") / "prices.parquet"
    if px_f.exists():                                                # keep only days whose close matches our own
        ours = [pd.read_parquet(px_f, columns=["date", "ticker", "close"])]
        live_f = ROOT / "data" / "live" / "prices.parquet"
        if live_f.exists():
            ours.append(pd.read_parquet(live_f, columns=["date", "ticker", "close"]))
        ours = pd.concat(ours, ignore_index=True).drop_duplicates(["date", "ticker"], keep="last")
        m = df.merge(ours.rename(columns={"close": "our_close"}), on=["date", "ticker"], how="left")
        ok = (m["close"] / m["our_close"] - 1).abs() <= tolerance
        known = m["our_close"].notna()
        bad_share = (~ok & known).groupby(m["ticker"]).sum() / known.groupby(m["ticker"]).sum().clip(lower=1)
        dropped = sorted(bad_share[bad_share > max_bad].index)
        keep = ok & ~m["ticker"].isin(dropped)
        report = {"days_checked": int(known.sum()), "days_kept": int(keep.sum()), "days_no_close_of_ours": int((~known).sum()),
                  "stocks_left_out": dropped}
        df = m[keep].drop(columns="our_close")
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    out = path("clean") / "intraday_rv.parquet"
    df.to_parquet(out, index=False)
    per = df.groupby(df["date"].dt.year).agg(stocks=("ticker", "nunique"), days=("date", "nunique"))
    print(f"{len(df):,} stock-days, {df['ticker'].nunique()} stocks, {df['date'].min():%Y-%m-%d} to "
          f"{df['date'].max():%Y-%m-%d} -> {out}")
    if report:
        print(f"Checked against our closes: {report['days_kept']:,} of {report['days_checked']:,} days agree within "
              f"{tolerance:.0%}; {report['days_no_close_of_ours']:,} days had no close of ours and were left out. "
              f"Left out entirely (closes disagree on more than {max_bad:.0%} of days, likely another company under the "
              f"symbol): {', '.join(report['stocks_left_out']) or 'none'}")
        (path("clean") / "intraday_rv_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(per.to_string())
    return df


def probe() -> None:
    end = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(minutes=20)
    start = end - pd.Timedelta(days=8)
    for t in ("AAPL", "NVDA", "BRK-B"):
        bars = _bars(t.replace("-", "."), start, end)
        d = daily_measures(bars, t)
        vol = np.sqrt(d["rv"] * 252).mean() if len(d) else float("nan")
        print(f"{t}: {len(bars)} bars, {len(d)} trading days, average realized volatility {vol:.0%} a year")
        if len(d):
            print(d.tail(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="three stocks, last week; saves nothing")
    ap.add_argument("--combine", action="store_true", help="check and merge into data/clean/intraday_rv.parquet")
    ap.add_argument("--start", default=FIRST, help="first day (default 2016-01-01, where the free history starts)")
    ap.add_argument("--workers", type=int, default=WORKERS, help="stock-years fetched at the same time (default 3)")
    ap.add_argument("--tickers", nargs="+", help="only these (for a trial run)")
    a = ap.parse_args()
    if a.probe:
        probe()
    elif a.combine:
        combine()
    else:
        download(a.start, a.workers, [t.upper() for t in a.tickers] if a.tickers else None)

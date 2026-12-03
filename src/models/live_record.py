"""The live track record: every forecast the site has published, scored once its window has ended.

Since 16 Nov 2026 the daily ranking is written to data/live/forecasts/<day>.csv after each close, and (from
1 Dec 2026) the price ranges to data/live/range_log/<day>.csv, BEFORE anyone can know the outcome. This module
scores them against the prices that followed. It is the only test that no choice of ours can have shaped, so the
Track record page shows it first, with how many days it rests on.

  log_ranges(asof, rows)   save today's ranges (called by scripts/export_dashboard.py)
  score(prices)            -> {"ranking": {h: ...}, "ranges": {h: ...}, "since": ..., "next": {h: date}}
"""
import numpy as np
import pandas as pd

from src.config import ROOT

LIVE = ROOT / "data" / "live"
RANKS, RANGES = LIVE / "forecasts", LIVE / "range_log"
HORIZONS = (5, 20, 60)
LEVELS = ("50", "80", "90")


def log_ranges(asof, rows: list) -> None:
    """rows: [{ticker, horizon, close, lo50, hi50, lo80, hi80, lo90, hi90}] for the closing day `asof`.
    Rewritten if the day's pages are rebuilt (e.g. after a corrected close); never after the day has passed."""
    if not rows:
        return
    RANGES.mkdir(parents=True, exist_ok=True)
    f = RANGES / f"{pd.Timestamp(asof):%Y-%m-%d}.csv"
    pd.DataFrame(rows).assign(asof=f"{pd.Timestamp(asof):%Y-%m-%d}").to_csv(f, index=False)


def _read(folder) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv")) if folder.exists() else []
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True).assign(asof=lambda d: pd.to_datetime(d["asof"]))


def _ends(cal: np.ndarray, asof: pd.Series, h: int) -> pd.Series:
    """The trading day h days after each forecast day (NaT if it has not come yet)."""
    i = np.searchsorted(cal, asof.to_numpy())
    ok = (i < len(cal)) & (cal[np.minimum(i, len(cal) - 1)] == asof.to_numpy()) & (i + h < len(cal))
    out = np.full(len(asof), np.datetime64("NaT", "ns"))
    out[ok] = cal[(i + h)[ok]]
    return pd.Series(out, index=asof.index)


def score(prices: pd.DataFrame | None, benchmark: str = "SPY", model: str | None = None) -> dict:
    """prices: daily closes (ticker, date, close, adj_close) including the benchmark, as in data/live/prices.parquet.
    model: score only that model's rankings ("v1.0", "v1.2" ...). Logs from before 3 Dec 2026 have no model column:
    they were all made by v1.0."""
    out = {"ranking": {}, "ranges": {}, "since": None, "next": {}}
    if prices is None or prices.empty:
        return out
    px = prices[["ticker", "date", "close", "adj_close"]].copy()
    cal = np.sort(px.loc[px["ticker"] == benchmark, "date"].unique())
    if not len(cal):
        return out
    adj = px.set_index(["ticker", "date"])["adj_close"]
    close = px.set_index(["ticker", "date"])["close"]
    bench = px[px["ticker"] == benchmark].set_index("date")["adj_close"]
    look = lambda s, t, d: s.reindex(pd.MultiIndex.from_arrays([t, d])).to_numpy()

    f = _read(RANKS)
    if len(f):
        f["model"] = f["model"].fillna("v1.0") if "model" in f else "v1.0"
        if model:
            f = f[f["model"] == model]
    if len(f):
        out["since"] = f"{f['asof'].min():%Y-%m-%d}"
        for h in HORIZONS:
            g = f[f["horizon"] == h].copy()
            if g.empty:
                continue
            g["end"] = _ends(cal, g["asof"], h)
            pending = g[g["end"].isna()]
            if len(pending):
                first = pending["asof"].min()
                k = np.searchsorted(cal, first.to_datetime64())
                out["next"][str(h)] = f"{pd.Timestamp(cal[k] if k < len(cal) else first) + pd.offsets.BDay(h):%Y-%m-%d}"
            g = g.dropna(subset=["end"])
            if g.empty:
                continue
            stock = np.log(look(adj, g["ticker"], g["end"]) / look(adj, g["ticker"], g["asof"]))
            mkt = np.log(bench.reindex(g["end"]).to_numpy() / bench.reindex(g["asof"]).to_numpy())
            g["excess"] = stock - mkt
            g = g.dropna(subset=["excess"])
            if g.empty:
                continue
            ic = g.groupby("asof")[["score", "excess"]].apply(lambda d: d["score"].rank().corr(d["excess"].rank()) if len(d) >= 20 else np.nan).dropna()
            top, bot = g[g["pct"] > 0.8], g[g["pct"] <= 0.2]
            out["ranking"][str(h)] = {
                "days": int(g["asof"].nunique()), "forecasts": int(len(g)),
                "first": f"{g['asof'].min():%Y-%m-%d}", "last": f"{g['asof'].max():%Y-%m-%d}",
                "rank_ic": round(float(ic.mean()), 4) if len(ic) else None,
                "ic_positive_days": int((ic > 0).sum()),
                "hit_rate": round(float(((g["pct"] > 0.5) == (g["excess"] > 0)).mean()), 4),
                "top20_beat": round(float((top["excess"] > 0).mean()), 4) if len(top) else None,
                "bottom20_beat": round(float((bot["excess"] > 0).mean()), 4) if len(bot) else None}

    r = _read(RANGES)
    if len(r):
        out["since_ranges"] = f"{r['asof'].min():%Y-%m-%d}"
        for h in HORIZONS:
            g = r[r["horizon"] == h].copy()
            if g.empty:
                continue
            g["end"] = _ends(cal, g["asof"], h)
            g = g.dropna(subset=["end"])
            # bands are in the prices of their day; a split since then rescales today's file, so undo it
            then = look(close, g["ticker"], g["asof"])
            g["final"] = look(close, g["ticker"], g["end"]) * g["close"].to_numpy() / then
            g = g.dropna(subset=["final"])
            if g.empty:
                continue
            out["ranges"][str(h)] = {"days": int(g["asof"].nunique()), "forecasts": int(len(g)),
                                     "held": {lv: round(float(((g["final"] >= g[f"lo{lv}"]) & (g["final"] <= g[f"hi{lv}"])).mean()), 4)
                                              for lv in LEVELS}}
    return out

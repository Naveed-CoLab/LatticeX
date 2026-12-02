"""Where does a model work, and where does it fail? One run's forecasts split into groups.

    python -m scripts.breakdown results/<run>                      one run, every split
    python -m scripts.breakdown results/<run_a> results/<run_b>    two runs on the same dates: B minus A per group

A single average hides a lot: a model can be good on the biggest companies and useless on the smallest, or work
in calm markets and fail in a crash. Every split below uses only what was known on the forecast date, except
"market over the window", which is labelled as after the fact (it says when the model was right, not when to use it).

  size        the stock's average daily trading value (price x volume, last 60 days) against the other members
              that day: largest third, middle third, smallest third of the S&P 500. Trading value tracks market
              value closely and needs only prices.
  sector      from the industry code each company files with the SEC (data/live/companies.json; today's code)
  market mood SPY's swings over the last 20 days against all days in the test years: calm, normal, stressed third
  trend       SPY's return over the last 60 days: market rising or falling before the forecast
  window      SPY's return over the forecast window itself (after the fact)

Scores per group: rank IC (mean of the daily rank correlations, with its Newey-West t), hit rate against the
market, and top fifth minus bottom fifth (mean excess return).
"""
import numpy as np
import pandas as pd

from src.eval.metrics import daily_rank_ic, hit_rate, nw_tstat


def date_groups(prices: pd.DataFrame, benchmark: str, h: int) -> pd.DataFrame:
    """Per date: market mood, trend before, market over the window (after the fact)."""
    b = prices[prices["ticker"] == benchmark].sort_values("date").set_index("date")["adj_close"]
    r = np.log(b).diff()
    out = pd.DataFrame(index=b.index)
    out["vol20"] = r.rolling(20, min_periods=15).std() * np.sqrt(252)
    out["trend"] = np.where(b / b.shift(60) - 1 >= 0, "rising before", "falling before")
    out.loc[b.shift(60).isna(), "trend"] = None
    after = b.shift(-h) / b - 1
    out["window"] = np.where(after >= 0, "market up over the window", "market down over the window")
    out.loc[after.isna(), "window"] = None
    return out.reset_index()


def stock_groups(prices: pd.DataFrame) -> pd.DataFrame:
    """Per date and ticker: 60-day average trading value (needs a 'close' or adj_close and 'volume')."""
    p = prices.sort_values(["ticker", "date"])
    px = p["close"] if "close" in p else p["adj_close"]
    dv = (px * p["volume"]).groupby(p["ticker"], sort=False).rolling(60, min_periods=40).mean().reset_index(level=0, drop=True)
    return pd.DataFrame({"date": p["date"].values, "ticker": p["ticker"].values, "dollar_vol": dv.values})


def size_thirds(frame: pd.DataFrame) -> pd.Series:
    """Largest / middle / smallest third by trading value among the stocks on each date (needs dollar_vol)."""
    q = frame.groupby("date")["dollar_vol"].rank(pct=True)
    out = pd.Series(np.select([q > 2 / 3, q > 1 / 3, q > 0], ["largest third", "middle third", "smallest third"], ""),
                    index=frame.index).replace("", np.nan)
    return out.astype(object)


def _score(df: pd.DataFrame, lags: int) -> dict:
    d = df.assign(y_pred=df["y_raw"]) if "y_raw" in df else df
    ic = daily_rank_ic(d)
    q = d.groupby("date")["y_pred"].rank(pct=True)
    top, bot = d.loc[q > 0.8, "y_true"], d.loc[q <= 0.2, "y_true"]
    return {"days": int(d["date"].nunique()), "forecasts": int(len(d)),
            "rank_ic": float(ic.mean()) if len(ic) else np.nan,
            "t": nw_tstat(ic, lags) if len(ic) > 2 and ic.std() > 0 else np.nan,
            "ic_positive_share": float((ic > 0).mean()) if len(ic) else np.nan,
            "hit_rate": hit_rate(d["y_true"], d["y_pred"]),
            "top_minus_bottom": float(top.mean() - bot.mean()) if len(top) and len(bot) else np.nan}


def label(preds: pd.DataFrame, prices: pd.DataFrame, benchmark: str, h: int, sectors: dict | None = None) -> pd.DataFrame:
    """Add the group columns to a run's predictions (one model)."""
    p = preds.merge(stock_groups(prices), on=["date", "ticker"], how="left")
    p["size"] = size_thirds(p)
    dg = date_groups(prices, benchmark, h)
    p = p.merge(dg, on="date", how="left")
    cuts = p.drop_duplicates("date")["vol20"].quantile([1 / 3, 2 / 3]).values      # thirds of the test days
    p["mood"] = pd.cut(p["vol20"], [-np.inf, *cuts, np.inf], labels=["calm market", "normal market", "stressed market"]).astype(object)
    if sectors:
        p["sector"] = p["ticker"].map(sectors)
    return p


SPLITS = ("size", "sector", "mood", "trend", "window")


def breakdown(labelled: pd.DataFrame, lags: int) -> pd.DataFrame:
    rows = [{"split": "all", "group": "all", **_score(labelled, lags)}]
    for col in SPLITS:
        if col not in labelled or labelled[col].isna().all():
            continue
        for g, d in labelled.dropna(subset=[col]).groupby(col):
            if d["date"].nunique() >= 10:
                rows.append({"split": col, "group": g, **_score(d, lags)})
    return pd.DataFrame(rows)


def paired(a: pd.DataFrame, b: pd.DataFrame, lags: int) -> pd.DataFrame:
    """B minus A, date by date, inside each group (both labelled; same model column removed)."""
    def ics(d):
        return daily_rank_ic(d.assign(y_pred=d["y_raw"]) if "y_raw" in d else d)
    rows = []
    groups = [("all", "all", a, b)]
    for col in SPLITS:
        if col in a and col in b and not a[col].isna().all():
            for g in a[col].dropna().unique():
                groups.append((col, g, a[a[col] == g], b[b[col] == g]))
    for col, g, x, y in groups:
        d = (ics(y) - ics(x)).dropna()
        if len(d) < 10:
            continue
        yrs = pd.DataFrame({"d": d.values, "y": pd.to_datetime(d.index).year}).groupby("y")["d"].mean()
        rows.append({"split": col, "group": g, "days": len(d), "ic_a": float(ics(x).mean()), "ic_b": float(ics(y).mean()),
                     "diff": float(d.mean()), "paired_t": nw_tstat(d.values, lags) if d.std() > 0 else np.nan,
                     "years_better": f"{int((yrs > 0).sum())} of {len(yrs)}"})
    return pd.DataFrame(rows)


def factor_ic(test: pd.DataFrame, feats: list, y: str, size: pd.Series | None = None) -> tuple:
    """How well each input on its own ranked the outcome: mean daily rank IC per test year, and per size third.
    test: rows on the evaluation dates with the inputs and the outcome. -> (by_year, by_size) DataFrames."""
    t = test[["date", y] + list(feats)].copy()
    t["year"] = t["date"].dt.year
    yr = t.groupby("date")[y].rank()

    def per_date(frame, ranks):
        out = {}
        for c in feats:
            xr = frame.groupby("date")[c].rank()
            ok = xr.notna() & ranks.notna()
            g = pd.DataFrame({"date": frame["date"][ok], "x": xr[ok], "y": ranks[ok]})
            out[c] = g.groupby("date")[["x", "y"]].apply(lambda d: d["x"].corr(d["y"]) if len(d) >= 20 else np.nan)
        return pd.DataFrame(out)

    daily = per_date(t, yr)
    by_year = daily.groupby(pd.to_datetime(daily.index).year).mean().T
    by_year["all"] = daily.mean()
    by_year = by_year.sort_values("all", key=lambda s: -s.abs())
    by_size = None
    if size is not None:
        parts = {}
        for g in ["largest third", "middle third", "smallest third"]:
            m = np.asarray(size) == g
            if m.sum():
                sub = t[m]
                parts[g] = per_date(sub, sub.groupby("date")[y].rank()).mean()
        by_size = pd.DataFrame(parts).loc[by_year.index]
    return by_year, by_size

"""Six more inputs from prices we already have (v1.2 candidates, `--extra` in scripts/run_experiment.py).

Each is a documented effect in the research on stock returns; each uses only prices up to the close of the day,
and each is ranked across stocks on every date like every other input.

  hi52        how close the price is to its 52-week high (George & Hwang 2004: stocks near their high keep
              doing better; investors anchor on the high and are slow to push the price through it)
  resid_mom   residual momentum: the past year's return without the last month, after taking out what the
              market explains, divided by its own volatility (Blitz, Huij & Martens 2011: steadier than plain
              momentum and does not crash with the market)
  max_21      the biggest one-day gain in the last month, a "lottery" stock (Bali, Cakici & Whitelaw 2011:
              stocks with a recent huge jump tend to lag afterwards)
  season      the stock's average return in the same calendar month of the last five years (Heston & Sadka
              2008: some stocks do well in the same month year after year)
  amihud_21   price impact: average daily move per dollar traded in the last month, log (Amihud 2002)
  ind_mom     the six-month return (without the last month) of the other companies in the same industry, by
              the first two digits of the SEC industry code (Moskowitz & Grinblatt 1999). Needs the company
              list with industry codes (data/clean/companies.json, or data/live/companies.json); without it
              this input is left empty.
"""
import json

import numpy as np
import pandas as pd

from src.config import ROOT, path

EXTRA_FEATURES = ["hi52", "resid_mom", "max_21", "season", "amihud_21", "ind_mom"]


def _roll(g: pd.core.groupby.SeriesGroupBy, n: int, how: str, min_periods: int | None = None) -> pd.Series:
    r = g.rolling(n, min_periods=min_periods or n)
    return getattr(r, how)().reset_index(level=0, drop=True)


def industry_codes() -> dict:
    """{ticker: two-digit SEC industry code} from the companies file written by the daily SEC check."""
    for f in (path("clean") / "companies.json", ROOT / "data" / "live" / "companies.json"):
        if f.exists():
            raw = json.loads(f.read_text(encoding="utf-8"))
            out = {}
            for t, v in raw.items():
                try:
                    out[t] = int(str(v.get("sic"))[:2])
                except (TypeError, ValueError):
                    continue
            return out
    return {}


def extra_features(prices: pd.DataFrame, benchmark: str = "SPY", sic2: dict | None = None) -> pd.DataFrame:
    """prices: date, ticker, adj_close, volume (one row per trading day per ticker, as after align_to_calendar).
    Returns date, ticker and the six inputs (not ranked; build_panel ranks them across stocks on each date)."""
    p = prices[["date", "ticker", "adj_close", "volume"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = p.groupby("ticker", sort=False)
    # carry the last price over empty days before taking the change, explicitly (pandas' old default, which the
    # trained v1.2 model saw; newer pandas no longer does this by itself)
    ret = g["adj_close"].ffill().groupby(p["ticker"], sort=False).pct_change(fill_method=None)
    lr = np.log1p(ret)
    out = p[["date", "ticker"]].copy()

    hi = _roll(g["adj_close"], 252, "max", 200)
    out["hi52"] = p["adj_close"] / hi - 1

    out["max_21"] = _roll(ret.groupby(p["ticker"], sort=False), 21, "max", 15)

    dv = (p["adj_close"] * p["volume"]).where(p["volume"] > 0)
    illiq = (ret.abs() / dv).replace([np.inf, -np.inf], np.nan)
    out["amihud_21"] = np.log(_roll(illiq.groupby(p["ticker"], sort=False), 21, "mean", 15) * 1e9)

    # residual momentum: daily return minus beta x market, beta from the past year
    m = p[["date"]].merge(p.loc[p["ticker"] == benchmark, ["date"]].assign(rm=lr[p["ticker"] == benchmark].values), on="date", how="left")["rm"]
    rm = pd.Series(m.values, index=p.index)
    t = p["ticker"]
    e_rm = _roll(rm.groupby(t, sort=False), 252, "mean", 150)
    e_r = _roll(lr.groupby(t, sort=False), 252, "mean", 150)
    e_rrm = _roll((lr * rm).groupby(t, sort=False), 252, "mean", 150)
    e_rm2 = _roll((rm * rm).groupby(t, sort=False), 252, "mean", 150)
    beta = (e_rrm - e_r * e_rm) / (e_rm2 - e_rm ** 2)
    resid = lr - beta * rm
    rs = resid.groupby(t, sort=False)
    s_sum = _roll(rs, 231, "sum", 150).groupby(t, sort=False).shift(21)
    s_std = _roll(rs, 231, "std", 150).groupby(t, sort=False).shift(21)
    out["resid_mom"] = s_sum / (s_std * np.sqrt(231))

    # seasonality: the same calendar month in each of the last five years
    me = p.assign(ym=p["date"].dt.to_period("M")).groupby(["ticker", "ym"], sort=False)["adj_close"].last().reset_index()
    me["mret"] = me.groupby("ticker", sort=False)["adj_close"].ffill().groupby(me["ticker"], sort=False).pct_change(fill_method=None)
    wide = me.pivot(index="ym", columns="ticker", values="mret").sort_index()
    wide = wide.reindex(pd.period_range(wide.index.min(), wide.index.max(), freq="M"))
    lags = [wide.shift(12 * k) for k in range(1, 6)]
    stack = np.stack([x.values for x in lags])
    cnt = np.sum(~np.isnan(stack), axis=0)
    avg = np.where(cnt >= 2, np.nansum(stack, axis=0) / np.maximum(cnt, 1), np.nan)
    seas = pd.DataFrame(avg, index=wide.index, columns=wide.columns).stack().rename("season").reset_index()
    seas.columns = ["ym", "ticker", "season"]
    out = out.assign(ym=out["date"].dt.to_period("M")).merge(seas, on=["ym", "ticker"], how="left").drop(columns="ym")

    # industry momentum: the other companies with the same two-digit SEC code
    sic2 = industry_codes() if sic2 is None else sic2
    out["ind_mom"] = np.nan
    if sic2:
        mom = (g["adj_close"].shift(21) / g["adj_close"].shift(126) - 1).rename("mom")
        x = p[["date", "ticker"]].assign(mom=mom.values, ind=p["ticker"].map(sic2).values).dropna(subset=["ind", "mom"])
        grp = x.groupby(["date", "ind"])["mom"]
        tot, n = grp.transform("sum"), grp.transform("count")
        x["ind_mom"] = np.where(n >= 3, (tot - x["mom"]) / (n - 1).clip(lower=1), np.nan)
        out = out.drop(columns="ind_mom").merge(x[["date", "ticker", "ind_mom"]], on=["date", "ticker"], how="left")
    return out[["date", "ticker"] + EXTRA_FEATURES]

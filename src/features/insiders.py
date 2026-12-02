"""Insider-trading features, point in time.

A trade counts from the trading day AFTER its Form 4 was filed (the form, not the trade, makes it public). Only
officers and directors count; a fund that merely owns 10% trades for other reasons. Every feature is ranked
across stocks on each date, like all other inputs. A stock whose filings we can match but that had no trades in
the window gets a zero (no insider activity is information); a stock we cannot match at all stays empty.

  ins_buyers_90  how many different insiders bought shares on the open market (filed in the last 90 days)
  ins_buy_30     log of the dollar value they bought (last 30 days)
  ins_sell_90    log of the dollar value they sold (last 90 days)
  ins_net_90     (bought - sold) / (bought + sold), last 90 days; 0 when there were no trades
"""
import numpy as np
import pandas as pd

INSIDER_FEATURES = ["ins_buyers_90", "ins_buy_30", "ins_sell_90", "ins_net_90"]


def ticker_cik(pairs: pd.DataFrame | None) -> dict:
    """{cik: ticker} from the (ticker, cik) pairs already matched for the SEC accounts and 8-K filings."""
    if pairs is None or pairs.empty:
        return {}
    p = pairs.dropna().drop_duplicates()
    p = p[~p["cik"].duplicated(keep=False)]                        # a CIK that maps to two tickers is ambiguous: skip
    return dict(zip(p["cik"].astype(int), p["ticker"]))


def match(trades: pd.DataFrame, cik_to_ticker: dict, spells: pd.DataFrame | None = None) -> pd.DataFrame:
    """Give each trade our ticker: by company number first; otherwise by the ticker as filed, but only while
    that ticker was an index member (a reused ticker outside its membership belongs to another company)."""
    t = trades.copy()
    t["ticker"] = t["issuer_cik"].map(cik_to_ticker)
    if spells is not None and t["ticker"].isna().any():
        known = set(cik_to_ticker.values())
        cand = t[t["ticker"].isna() & t["symbol"].isin(set(spells["ticker"]) - known)]
        s = spells[["ticker", "start", "end"]].rename(columns={"ticker": "symbol"})
        c = cand.reset_index().merge(s, on="symbol")
        ok = (c["filed"] >= c["start"].fillna(pd.Timestamp("1990-01-01"))) & (c["end"].isna() | (c["filed"] <= c["end"]))
        hit = c.loc[ok].drop_duplicates("index").set_index("index")["symbol"]
        t.loc[hit.index, "ticker"] = hit
    return t.dropna(subset=["ticker"])


def insider_features(trades: pd.DataFrame, panel_index: pd.DataFrame, rank: bool = True) -> pd.DataFrame:
    """trades: matched rows (ticker, filed, owner_cik, insider, code, value). panel_index: (date, ticker) to fill."""
    out = panel_index[["date", "ticker"]].copy()
    for c in INSIDER_FEATURES:
        out[c] = np.nan
    t = trades[trades["insider"] & trades["code"].isin(["P", "S"])].copy()
    t["usable"] = t["filed"] + pd.to_timedelta(1, unit="D")                  # public from the next day
    t["value"] = t["value"].abs().fillna(0.0)
    covered = set(trades["ticker"])
    by = {k: v.sort_values("usable") for k, v in t.groupby("ticker", sort=False)}
    empty = t.iloc[0:0]
    for tk, g in out.groupby("ticker", sort=False):
        if tk not in covered:
            continue
        d = g["date"].to_numpy()
        e = by.get(tk, empty)
        u = e["usable"].to_numpy()
        buy = np.where(e["code"].eq("P"), e["value"], 0.0)
        sell = np.where(e["code"].eq("S"), e["value"], 0.0)
        cb, cs = np.concatenate([[0], np.cumsum(buy)]), np.concatenate([[0], np.cumsum(sell)])
        hi = np.searchsorted(u, d, side="right")                     # trades usable on or before date d
        lo90 = np.searchsorted(u, d - np.timedelta64(90, "D"), side="right")
        lo30 = np.searchsorted(u, d - np.timedelta64(30, "D"), side="right")
        b90, s90, b30 = cb[hi] - cb[lo90], cs[hi] - cs[lo90], cb[hi] - cb[lo30]
        owners = e["owner_cik"].to_numpy()
        isbuy = e["code"].eq("P").to_numpy()
        buyers = np.array([len(set(owners[a:b][isbuy[a:b]])) for a, b in zip(lo90, hi)], dtype=float)
        out.loc[g.index, "ins_buyers_90"] = buyers
        out.loc[g.index, "ins_buy_30"] = np.log1p(b30)
        out.loc[g.index, "ins_sell_90"] = np.log1p(s90)
        tot = b90 + s90
        out.loc[g.index, "ins_net_90"] = np.where(tot > 0, (b90 - s90) / np.where(tot > 0, tot, 1), 0.0)
    if rank:
        r = out.groupby("date")[INSIDER_FEATURES].rank(pct=True) - 0.5
        out[INSIDER_FEATURES] = r
    return out

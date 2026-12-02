"""8-K event inputs, point in time.

Companies must file an 8-K within four business days of a material event. A filing counts from the close of the
day it was ACCEPTED by the SEC if that was before 4 pm New York time, otherwise from the next day (the SEC's own
time stamp, to the second). Without a time stamp it counts from the day after the filing date. Every input is
ranked across stocks on each date; a company whose filings we have gets 0 for "no such event", a company we
could not match stays empty.

  ev_days_since_earn  log of days since its last earnings 8-K (item 2.02): reports cluster, and the weeks just
                      after one behave differently from the weeks before the next
  ev_count_30         how many 8-Ks it filed in the last 30 days (how much is happening)
  ev_neg_90           filings with a negative item in the last 90 days: restructuring, write-down, auditor change,
                      ended agreement, cyber incident (severity 2)
  ev_severe_365       severe filings in the last year: restatement, bankruptcy, debt acceleration, delisting notice
  ev_mgmt_180         director or senior-officer changes in the last 180 days (item 5.02)
  ev_deal_90          material agreements and completed acquisitions in the last 90 days (items 1.01, 2.01)
"""
import numpy as np
import pandas as pd

EVENT_FEATURES = ["ev_days_since_earn", "ev_count_30", "ev_neg_90", "ev_severe_365", "ev_mgmt_180", "ev_deal_90"]
NEG = ["ev_restructuring", "ev_impairment", "ev_auditor_change", "ev_agreement_ended", "ev_cyber_incident"]
SEVERE = ["ev_restatement", "ev_bankruptcy", "ev_debt_trigger", "ev_delisting_notice"]


def usable_dates(ev: pd.DataFrame) -> pd.Series:
    """The first trading-day close at which each filing was public."""
    filed = pd.to_datetime(ev["filed"]).dt.normalize()
    out = filed + pd.offsets.BDay(1)
    if "accepted" in ev:
        acc = pd.to_datetime(ev["accepted"], utc=True, errors="coerce")
        ny = acc.dt.tz_convert("America/New_York")
        day = ny.dt.tz_localize(None).dt.normalize()
        before_close = ny.dt.hour < 16
        when = day.where(before_close, day + pd.offsets.BDay(1))
        weekend = when.dt.dayofweek >= 5
        when = when.where(~weekend, when + pd.offsets.BDay(1))
        out = when.where(acc.notna(), out)
    return out


def event_features(ev: pd.DataFrame, panel_index: pd.DataFrame, rank: bool = True) -> pd.DataFrame:
    """ev: rows of data/clean/sec_events.parquet. panel_index: (date, ticker) rows to fill."""
    out = panel_index[["date", "ticker"]].copy()
    for c in EVENT_FEATURES:
        out[c] = np.nan
    e = ev.copy()
    e["usable"] = usable_dates(e)
    for c in NEG + SEVERE + ["ev_earnings", "ev_management_change", "ev_agreement", "ev_acquisition"]:
        e[c] = e[c].astype(bool) if c in e else False
    e["neg"] = e[NEG].any(axis=1)
    e["severe"] = e[SEVERE].any(axis=1)
    e["deal"] = e["ev_agreement"] | e["ev_acquisition"]
    by = {k: v.sort_values("usable") for k, v in e.groupby("ticker", sort=False)}
    day = np.timedelta64(1, "D")
    for tk, g in out.groupby("ticker", sort=False):
        f = by.get(tk)
        if f is None:
            continue
        d = g["date"].to_numpy()
        u = f["usable"].to_numpy()
        hi = np.searchsorted(u, d, side="right")                  # filings public on or before d

        def count(mask, days):
            c = np.concatenate([[0], np.cumsum(mask.to_numpy().astype(int))])
            lo = np.searchsorted(u, d - days * day, side="right")
            return c[hi] - c[lo]

        out.loc[g.index, "ev_count_30"] = count(pd.Series(True, index=f.index), 30)
        out.loc[g.index, "ev_neg_90"] = count(f["neg"], 90)
        out.loc[g.index, "ev_severe_365"] = count(f["severe"], 365)
        out.loc[g.index, "ev_mgmt_180"] = count(f["ev_management_change"], 180)
        out.loc[g.index, "ev_deal_90"] = count(f["deal"], 90)
        eu = f.loc[f["ev_earnings"], "usable"].to_numpy()
        if len(eu):
            k = np.searchsorted(eu, d, side="right")
            since = (d - eu[np.maximum(k - 1, 0)]) / day
            out.loc[g.index, "ev_days_since_earn"] = np.where(k > 0, np.log1p(since.astype(float)), np.nan)
    if rank:
        out[EVENT_FEATURES] = out.groupby("date")[EVENT_FEATURES].rank(pct=True) - 0.5
    return out

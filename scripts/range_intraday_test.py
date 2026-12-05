"""Does intraday volatility make the price ranges narrower at the same hit rate? (range model v2 vs v3 candidate)

    python -m scripts.range_intraday_test

Needs data/clean/intraday_rv.parquet (python -m src.ingest.alpaca_intraday, then --combine), prices.parquet and
sec_events.parquet. About 10-20 minutes and 4-5 GB of memory; CPU only (a GPU does not help).

What is compared, on exactly the same weekly forecasts (S&P 500 members on each Wednesday, 2017-2024, every
stock-week that has intraday data), walk-forward: each test year is fitted only on windows that ended before it.
  v2   the range model in the product (src/models/vol_ranges.py)
  v3   the same model with four more inputs from 5-minute bars, the "HAR" set (Corsi 2009; Patton & Sheppard 2015):
       realized volatility of the last day, week (5 days) and month (22 days), and the month's downside
       semivariance (volatility from falling prices only)
Both get their up/down multipliers fitted the same way, so both aim at 50 / 80 / 90%; the question is how wide each
has to be to get there.

Rule, fixed before the first run (5 Dec 2026). v3 replaces v2 only if, at 5, 20 AND 60 trading days:
  1. its 80% and 90% ranges hold within 1 point of their aim over 2017-2024 (79-81%, 89-91%), like v2's must;
  2. its interval score at 80% (width plus a penalty for each miss, lower is better) is lower than v2's;
  3. better in at least 6 of the 8 test years;
  4. the week-by-week gain has a Newey-West t of 2 or more.
"Narrower" is then reported as the change in average and in typical (median) 80% and 90% width: a better
volatility forecast puts the width where the risk is, so the median can fall more than the average. Results are published whatever they are.

Output: results/<time>_ranges_intraday/summary.json and by_year.csv, and a table on screen.
"""
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import ROOT, path
from src.models import vol_ranges as vr

FIRST, LAST = 2017, 2024
HAR = ["rv1", "rv5", "rv22", "rsn22"]
RULE = {"coverage_tolerance": 0.01, "years_better": 6, "min_t": 2.0}


def intraday_measures(iv: pd.DataFrame) -> pd.DataFrame:
    """Per stock and day, known at that day's close, in daily-volatility units (square root of a daily variance)."""
    iv = iv[iv["n"] >= 30].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = iv.groupby("ticker", sort=False)
    roll = lambda col, n, mp: g[col].rolling(n, min_periods=mp).mean().reset_index(level=0, drop=True)
    return pd.DataFrame({"ticker": iv["ticker"], "date": iv["date"], "rv1": np.sqrt(iv["rv"]),
                         "rv5": np.sqrt(roll("rv", 5, 4)), "rv22": np.sqrt(roll("rv", 22, 15)),
                         "rsn22": np.sqrt(roll("rv_down", 22, 15))})


def design_v3(m: pd.DataFrame) -> np.ndarray:
    lg = lambda c: np.log(m[c].astype(float).clip(lower=1e-4))
    return np.column_stack([vr.design(m)] + [lg(c) for c in HAR])


def fit(m: pd.DataFrame, h: int, design) -> dict:
    """vr.fit with the regression inputs as a parameter (levels only)."""
    tr = m[m["rv"] > 0]
    beta, *_ = np.linalg.lstsq(design(tr), np.log(tr["rv"].to_numpy()), rcond=None)
    z = m["fwd"].to_numpy() / (np.exp(design(m) @ beta) * np.sqrt(h))
    earn = m["earn"].to_numpy().astype(bool)
    q = {}
    for flag in (False, True):
        k = earn == flag
        if k.sum() < 500:
            k = np.ones(len(m), dtype=bool)
        q[flag] = {lv: (float(np.quantile(z[k], (1 - lv) / 2)), float(np.quantile(z[k], (1 + lv) / 2))) for lv in vr.LEVELS}
    return {"beta": beta, "q": q}


def bounds(m: pd.DataFrame, h: int, fitted: dict, design) -> dict:
    base = np.exp(design(m) @ fitted["beta"]) * np.sqrt(h)
    e = m["earn"].to_numpy().astype(bool)
    return {lv: (np.where(e, fitted["q"][True][lv][0], fitted["q"][False][lv][0]) * base,
                 np.where(e, fitted["q"][True][lv][1], fitted["q"][False][lv][1]) * base) for lv in vr.LEVELS}


def interval_score(a, lo, hi, lv):
    """Winkler score in price terms: width + (2 / (1 - level)) x how far outside the price landed. Lower is better."""
    alpha = 1 - lv
    L, H, A = np.exp(lo), np.exp(hi), np.exp(a)
    return (H - L) + 2 / alpha * (L - A) * (A < L) + 2 / alpha * (A - H) * (A > H)


def nw_t(x: np.ndarray, lags: int) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan")
    d = x - x.mean()
    v = d @ d / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def run_horizon(m: pd.DataFrame, h: int) -> tuple:
    rows, weekly = [], []
    for y in range(FIRST, LAST + 1):
        train, test = m[m["d_end"] < pd.Timestamp(f"{y}-01-01")], m[m["year"] == y]
        if len(train) < 5000 or test.empty:
            continue
        a = test["fwd"].to_numpy()
        res = {}
        for name, design in (("v2", vr.design), ("v3", design_v3)):
            b = bounds(test, h, fit(train, h, design), design)
            res[name] = {lv: {"hit": (a >= b[lv][0]) & (a <= b[lv][1]), "w": np.exp(b[lv][1]) - np.exp(b[lv][0]),
                              "is": interval_score(a, b[lv][0], b[lv][1], lv)} for lv in (0.8, 0.9)}
        rec = {"horizon": h, "year": y, "n": int(len(test))}
        for name in ("v2", "v3"):
            for lv in (0.8, 0.9):
                k = int(lv * 100)
                rec[f"{name}_held{k}"] = float(res[name][lv]["hit"].mean())
                rec[f"{name}_width{k}"] = float(res[name][lv]["w"].mean())
                rec[f"{name}_is{k}"] = float(res[name][lv]["is"].mean())
        rows.append(rec)
        d = pd.DataFrame({"date": test["date"].to_numpy(), "gain": res["v2"][0.8]["is"] - res["v3"][0.8]["is"],
                          "v2h80": res["v2"][0.8]["hit"], "v3h80": res["v3"][0.8]["hit"],
                          "v2h90": res["v2"][0.9]["hit"], "v3h90": res["v3"][0.9]["hit"],
                          "v2w80": res["v2"][0.8]["w"], "v3w80": res["v3"][0.8]["w"],
                          "v2w90": res["v2"][0.9]["w"], "v3w90": res["v3"][0.9]["w"],
                          "v2is": res["v2"][0.8]["is"], "v3is": res["v3"][0.8]["is"]})
        weekly.append(d)
    by_year = pd.DataFrame(rows)
    w = pd.concat(weekly, ignore_index=True)
    per_week = w.groupby("date")["gain"].mean().sort_index().to_numpy()
    tol = RULE["coverage_tolerance"]
    s = {"forecasts": int(len(w)), "first": f"{w['date'].min():%Y-%m-%d}", "last": f"{w['date'].max():%Y-%m-%d}"}
    for name in ("v2", "v3"):
        s[name] = {"held80": float(w[f"{name}h80"].mean()), "held90": float(w[f"{name}h90"].mean()),
                   "width80": float(w[f"{name}w80"].mean()), "width90": float(w[f"{name}w90"].mean()),
                   "median_width80": float(w[f"{name}w80"].median()), "median_width90": float(w[f"{name}w90"].median()),
                   "interval_score80": float(w[f"{name}is"].mean())}
    s["narrower80"] = 1 - s["v3"]["width80"] / s["v2"]["width80"]
    s["narrower90"] = 1 - s["v3"]["width90"] / s["v2"]["width90"]
    s["median_narrower80"] = 1 - s["v3"]["median_width80"] / s["v2"]["median_width80"]
    s["median_narrower90"] = 1 - s["v3"]["median_width90"] / s["v2"]["median_width90"]
    s["years_better"] = int((by_year["v3_is80"] < by_year["v2_is80"]).sum())
    s["years"] = int(len(by_year))
    s["paired_t"] = nw_t(per_week, max(math.ceil(h / 5) - 1, 0))
    s["passes"] = {
        "coverage": bool(abs(s["v3"]["held80"] - 0.8) <= tol and abs(s["v3"]["held90"] - 0.9) <= tol),
        "interval_score_lower": bool(s["v3"]["interval_score80"] < s["v2"]["interval_score80"]),
        "years_better": bool(s["years_better"] >= RULE["years_better"]),
        "paired_t": bool(s["paired_t"] >= RULE["min_t"])}
    s["passes"]["all"] = all(s["passes"].values())
    return s, by_year


def main() -> None:
    f_iv = path("clean") / "intraday_rv.parquet"
    if not f_iv.exists():
        raise SystemExit("data/clean/intraday_rv.parquet is missing: run python -m src.ingest.alpaca_intraday --combine first.")
    u = pd.read_csv(ROOT / "config" / "universe.csv", parse_dates=["start", "end"])
    u = u[u["type"] == "stock"]
    cols = ["ticker", "date", "open", "high", "low", "close", "adj_close"]
    allpx = pd.read_parquet(path("clean") / "prices.parquet", columns=cols)
    allpx = allpx[(allpx[cols[2:]] > 0).all(axis=1)]
    px = allpx[allpx["ticker"].isin(u["ticker"])].sort_values(["ticker", "date"]).reset_index(drop=True)
    spy = allpx[allpx["ticker"] == "SPY"].sort_values("date")
    ev = pd.read_parquet(path("clean") / "sec_events.parquet")
    est, et = vr.expected_earnings(ev), vr.earnings_typical(px, ev)
    print("Measuring volatility (daily and intraday)", flush=True)
    f = vr.features(px, spy)
    har = intraday_measures(pd.read_parquet(f_iv, columns=["date", "ticker", "n", "rv", "rv_down"]))
    out_dir = path("results") / f"{datetime.now():%Y%m%d_%H%M}_ranges_intraday"
    summary = {"rule": RULE | {"text": __doc__.split("Rule, fixed")[1].split("Output:")[0].strip()},
               "inputs_added": HAR, "test_years": [FIRST, LAST], "horizons": {}}
    years = []
    for h in vr.HORIZONS:
        m = vr.panel(f, u, est, h, et).merge(har, on=["ticker", "date"], how="inner").dropna(subset=HAR)
        m = m[(m[HAR] > 0).all(axis=1)].reset_index(drop=True)
        s, by_year = run_horizon(m, h)
        summary["horizons"][str(h)] = s
        years.append(by_year)
        print(f"\n{h} trading days, {s['forecasts']:,} forecasts ({s['first']} to {s['last']}):\n"
              f"  80% range held   v2 {s['v2']['held80']:.1%}   v3 {s['v3']['held80']:.1%}\n"
              f"  90% range held   v2 {s['v2']['held90']:.1%}   v3 {s['v3']['held90']:.1%}\n"
              f"  80% width        v2 {s['v2']['width80']:.2%}   v3 {s['v3']['width80']:.2%}   ({s['narrower80']:+.1%} narrower)\n"
              f"  90% width        v2 {s['v2']['width90']:.2%}   v3 {s['v3']['width90']:.2%}   ({s['narrower90']:+.1%} narrower)\n"
              f"  typical (median) stock-week: 80% width {s['median_narrower80']:+.1%} narrower, 90% {s['median_narrower90']:+.1%}\n"
              f"  interval score 80%: v3 better in {s['years_better']} of {s['years']} years, paired t {s['paired_t']:.2f}\n"
              f"  rule: {'PASS' if s['passes']['all'] else 'not met'} {s['passes']}", flush=True)
    ok = all(summary["horizons"][str(h)]["passes"]["all"] for h in vr.HORIZONS)
    summary["adopt_v3"] = ok
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.concat(years, ignore_index=True).to_csv(out_dir / "by_year.csv", index=False)
    print(f"\nVerdict by the rule fixed beforehand: {'ADOPT v3' if ok else 'keep v2'}. Saved to {out_dir}")


if __name__ == "__main__":
    main()

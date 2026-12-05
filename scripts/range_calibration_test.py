"""Can the price ranges hold their stated 80% / 90% again? Two calibration fixes, tested before any is used.

    python -m scripts.range_calibration_test                    1, 5, 20 and 60 trading days
    python -m scripts.range_calibration_test --horizons 1       tomorrow's range only

Needs data/clean/intraday_rv.parquet (for 1 day), prices.parquet and sec_events.parquet. About 15-25 minutes, CPU.

The problem (5 Dec 2026 tests): over 2017-2024 the ranges held 77.5-78.9% against an 80% aim, and the 2025-26
holdout showed the same. The multipliers that turn a volatility forecast into a range are fitted on all windows since
2000, and recent markets have had more surprises than that average.

The volatility forecast is the one in use for each horizon: v2 at 5, 20 and 60 days; v3 (v2 plus intraday inputs,
which passed its own test on 5 Dec 2026) at 1 day. Only the multipliers change:
  base       as in the product: multipliers from every window that ended before the test year
  recent     multipliers from the windows of the last 3 years only (the regression still learns from all years)
  adaptive   adaptive conformal calibration (Gibbs & Candes 2021): each week, as forecasts made earlier reach their end
             date, the level the multipliers are read at moves up a little after misses and down after hits:
             level += 0.01 x (share missed that week - share allowed to miss). Fixed setting, not tuned.

Rule, fixed before the first run (5 Dec 2026). For each horizon, a method replaces base only if, over 2017-2024:
  1. its 80% and 90% ranges hold within 1 point of their aim overall (79-81%, 89-91%);
  2. its 80% range holds within 2.5 points of 80% (77.5-82.5%) in at least 6 of the 8 years;
  3. its interval score at 80% (width plus a penalty for each miss, lower is better) is no more than 1% worse than base.
adaptive is the method of first choice; recent is used only where adaptive fails and recent passes. Expect ranges a few
percent wider: holding 80% instead of 78% costs width. Results are published whatever they are.

Output: results/<time>_ranges_calibration/summary.json and by_year.csv, and a table on screen.
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

from scripts.range_intraday_test import HAR, design_v3, fit, intraday_measures, interval_score
from src.config import ROOT, path
from src.models import vol_ranges as vr

FIRST, LAST = 2017, 2024
LEVELS = (0.8, 0.9)
GAMMA, RECENT_YEARS = 0.01, 3
RULE = {"overall_tolerance": 0.01, "yearly_tolerance": 0.025, "years_in_band": 6, "max_score_worse": 0.01}
T0 = time.time()


def step(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:4.1f} min] {msg}", flush=True)


def _z(m: pd.DataFrame, h: int, beta, design) -> np.ndarray:
    return m["fwd"].to_numpy() / (np.exp(design(m) @ beta) * np.sqrt(h))


def _q(z: np.ndarray, lv: float) -> tuple:
    lv = float(np.clip(lv, 0.30, 0.995))
    return float(np.quantile(z, (1 - lv) / 2)), float(np.quantile(z, (1 + lv) / 2))


def score_rows(test: pd.DataFrame, h: int, beta, design, lo_hi: dict) -> dict:
    """lo_hi[lv] = (lo, hi) arrays of standardized multipliers per row -> hits, widths, interval scores."""
    base = np.exp(design(test) @ beta) * np.sqrt(h)
    a = test["fwd"].to_numpy()
    out = {}
    for lv in LEVELS:
        lo, hi = lo_hi[lv][0] * base, lo_hi[lv][1] * base
        out[lv] = {"hit": (a >= lo) & (a <= hi), "w": np.exp(hi) - np.exp(lo), "is": interval_score(a, lo, hi, lv)}
    return out


def static_multipliers(cal: pd.DataFrame, test: pd.DataFrame, h: int, beta, design) -> dict:
    """Separate multipliers for windows with and without an expected earnings report, as in vol_ranges.fit."""
    z, earn_c = _z(cal, h, beta, design), cal["earn"].to_numpy().astype(bool)
    earn_t = test["earn"].to_numpy().astype(bool)
    out = {}
    for lv in LEVELS:
        q = {}
        for flag in (False, True):
            k = earn_c == flag
            q[flag] = _q(z[k] if k.sum() >= 500 else z, lv)
        out[lv] = (np.where(earn_t, q[True][0], q[False][0]), np.where(earn_t, q[True][1], q[False][1]))
    return out


def adaptive(train: pd.DataFrame, test: pd.DataFrame, h: int, beta, design, adj: dict) -> tuple:
    """Week by week through the test year; a forecast's hit or miss counts only once its window has ended."""
    z, earn_c = _z(train, h, beta, design), train["earn"].to_numpy().astype(bool)
    zz = {flag: (z[earn_c == flag] if (earn_c == flag).sum() >= 500 else z) for flag in (False, True)}
    t = test.sort_values("date")
    a_all = t["fwd"].to_numpy()
    base_all = np.exp(design(t) @ beta) * np.sqrt(h)
    earn_all = t["earn"].to_numpy().astype(bool)
    pending, res = [], {lv: {"hit": [], "w": [], "is": [], "idx": []} for lv in LEVELS}
    dates = t["date"].to_numpy()
    for d in np.unique(dates):
        for e in [p for p in pending if p[0] < d]:              # windows that ended before this week: learn from them
            for lv in LEVELS:
                adj[lv] += GAMMA * (e[1][lv] - (1 - lv))
            pending.remove(e)
        rows = np.flatnonzero(dates == d)
        missed = {}
        for lv in LEVELS:
            q = {flag: _q(zz[flag], lv + adj[lv]) for flag in (False, True)}
            e = earn_all[rows]
            lo = np.where(e, q[True][0], q[False][0]) * base_all[rows]
            hi = np.where(e, q[True][1], q[False][1]) * base_all[rows]
            a = a_all[rows]
            hit = (a >= lo) & (a <= hi)
            res[lv]["hit"].append(hit); res[lv]["w"].append(np.exp(hi) - np.exp(lo))
            res[lv]["is"].append(interval_score(a, lo, hi, lv)); res[lv]["idx"].append(rows)
            missed[lv] = 1 - hit.mean()
        pending.append((t["d_end"].to_numpy()[rows].max(), missed))
    out = {lv: {k: np.concatenate(res[lv][k]) for k in ("hit", "w", "is")} for lv in LEVELS}
    return out, adj


def run_horizon(m: pd.DataFrame, h: int, design) -> tuple:
    rows, agg = [], {k: {lv: {"hit": [], "w": [], "is": []} for lv in LEVELS} for k in ("base", "recent", "adaptive")}
    adj = {lv: 0.0 for lv in LEVELS}
    for y in range(FIRST, LAST + 1):
        start = pd.Timestamp(f"{y}-01-01")
        train, test = m[m["d_end"] < start], m[m["year"] == y]
        if len(train) < 5000 or test.empty:
            continue
        beta = fit(train, h, design)["beta"]
        recent = train[train["d_end"] >= start - pd.DateOffset(years=RECENT_YEARS)]
        res = {"base": score_rows(test, h, beta, design, static_multipliers(train, test, h, beta, design)),
               "recent": score_rows(test, h, beta, design, static_multipliers(recent, test, h, beta, design))}
        res["adaptive"], adj = adaptive(train, test, h, beta, design, adj)
        rec = {"horizon": h, "year": y, "n": int(len(test))}
        for k, r in res.items():
            for lv in LEVELS:
                for f in ("hit", "w", "is"):
                    agg[k][lv][f].append(r[lv][f])
                rec[f"{k}_held{int(lv * 100)}"] = float(r[lv]["hit"].mean())
                rec[f"{k}_width{int(lv * 100)}"] = float(r[lv]["w"].mean())
            rec[f"{k}_is80"] = float(r[0.8]["is"].mean())
        rows.append(rec)
    by_year = pd.DataFrame(rows)
    s = {}
    for k in agg:
        c = {lv: {f: np.concatenate(agg[k][lv][f]) for f in ("hit", "w", "is")} for lv in LEVELS}
        s[k] = {"held80": float(c[0.8]["hit"].mean()), "held90": float(c[0.9]["hit"].mean()),
                "width80": float(c[0.8]["w"].mean()), "width90": float(c[0.9]["w"].mean()),
                "interval_score80": float(c[0.8]["is"].mean()),
                "years_in_band": int((by_year[f"{k}_held80"].sub(0.8).abs() <= RULE["yearly_tolerance"]).sum())}
    for k in ("recent", "adaptive"):
        s[k]["wider80_vs_base"] = s[k]["width80"] / s["base"]["width80"] - 1
        s[k]["passes"] = {
            "overall": bool(abs(s[k]["held80"] - 0.8) <= RULE["overall_tolerance"] and abs(s[k]["held90"] - 0.9) <= RULE["overall_tolerance"]),
            "steady": bool(s[k]["years_in_band"] >= RULE["years_in_band"]),
            "score": bool(s[k]["interval_score80"] <= s["base"]["interval_score80"] * (1 + RULE["max_score_worse"]))}
        s[k]["passes"]["all"] = all(s[k]["passes"].values())
    s["choice"] = "adaptive" if s["adaptive"]["passes"]["all"] else ("recent" if s["recent"]["passes"]["all"] else "base")
    s["years"] = int(len(by_year))
    return s, by_year


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20, 60])
    horizons = ap.parse_args().horizons
    step("1/5 Reading prices and SEC filings")
    u = pd.read_csv(ROOT / "config" / "universe.csv", parse_dates=["start", "end"])
    u = u[u["type"] == "stock"]
    cols = ["ticker", "date", "open", "high", "low", "close", "adj_close"]
    allpx = pd.read_parquet(path("clean") / "prices.parquet", columns=cols)
    allpx = allpx[(allpx[cols[2:]] > 0).all(axis=1)]
    px = allpx[allpx["ticker"].isin(u["ticker"])].sort_values(["ticker", "date"]).reset_index(drop=True)
    spy = allpx[allpx["ticker"] == "SPY"].sort_values("date")
    ev = pd.read_parquet(path("clean") / "sec_events.parquet")
    step("2/5 Earnings dates and typical earnings moves")
    est, et = vr.expected_earnings(ev), vr.earnings_typical(px, ev)
    step("3/5 Daily volatility measures (the longest step, about 5-10 minutes)")
    f = vr.features(px, spy)
    har = None
    if 1 in horizons:
        f_iv = path("clean") / "intraday_rv.parquet"
        if not f_iv.exists():
            raise SystemExit("data/clean/intraday_rv.parquet is missing (needed for 1 day): python -m src.ingest.alpaca_intraday --combine")
        step("4/5 Intraday volatility measures")
        har = intraday_measures(pd.read_parquet(f_iv, columns=["date", "ticker", "n", "rv", "rv_down"]))
    summary = {"rule": RULE | {"gamma": GAMMA, "recent_years": RECENT_YEARS,
                               "text": __doc__.split("Rule, fixed")[1].split("Output:")[0].strip()},
               "test_years": [FIRST, LAST], "horizons": {}}
    years = []
    for h in horizons:
        step(f"5/5 {h} trading day{'s' if h > 1 else ''}: forecast rows, then base / recent / adaptive for 2017-2024")
        m = vr.panel(f, u, est, h, et)
        design = vr.design
        if h == 1:
            m = m.merge(har, on=["ticker", "date"], how="inner").dropna(subset=HAR)
            m = m[(m[HAR] > 0).all(axis=1)].reset_index(drop=True)
            design = design_v3
        s, by_year = run_horizon(m, h, design)
        s["volatility_model"] = "v3 (with intraday)" if h == 1 else "v2"
        summary["horizons"][str(h)] = s
        years.append(by_year)
        line = lambda k: (f"  {k:<9} 80% held {s[k]['held80']:.1%}   90% held {s[k]['held90']:.1%}   80% width "
                          f"{s[k]['width80']:.2%}   score {s[k]['interval_score80']:.4f}   years within 77.5-82.5%: "
                          f"{s[k]['years_in_band']} of {s['years']}")
        print(f"\n{h} trading day{'s' if h > 1 else ''} ({s['volatility_model']}):\n{line('base')}\n{line('recent')}"
              f"  ({s['recent']['wider80_vs_base']:+.1%} width vs base)  rule: {'PASS' if s['recent']['passes']['all'] else 'not met'}\n"
              f"{line('adaptive')}  ({s['adaptive']['wider80_vs_base']:+.1%} width vs base)  rule: "
              f"{'PASS' if s['adaptive']['passes']['all'] else 'not met'} {s['adaptive']['passes']}\n"
              f"  -> use: {s['choice']}", flush=True)
    out_dir = path("results") / f"{datetime.now():%Y%m%d_%H%M}_ranges_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.concat(years, ignore_index=True).to_csv(out_dir / "by_year.csv", index=False)
    step("done")
    print("\nVerdict by the rule fixed beforehand: " + "; ".join(f"{h} days -> {summary['horizons'][str(h)]['choice']}"
                                                                 for h in horizons) + f". Saved to {out_dir}")


if __name__ == "__main__":
    main()

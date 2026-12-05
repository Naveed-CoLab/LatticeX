"""Tomorrow's price range (1 trading day): do intraday inputs make it narrower at the same hit rate?

    python -m scripts.range_tomorrow_test

Needs the same files as scripts/range_intraday_test.py (data/clean/intraday_rv.parquet, prices.parquet,
sec_events.parquet). About 10-15 minutes, CPU only.

Why a separate test: on 5 Dec 2026 the 5/20/60-day test said keep v2 (intraday inputs gave almost no narrowing over
those windows). Volatility research finds intraday measures help most for the very next day, and the site has no
1-day range yet. So this asks a new question with its own rule, written before its first run.

Compared on the same weekly forecasts (S&P 500 members on each Wednesday, the range for Thursday's close),
2017-2024, walk-forward (each test year fitted only on windows that ended before it):
  v2   the range model in the product, at 1 trading day
  v3   the same plus realized volatility of the last day, week and month and the month's downside semivariance

Rule, fixed before the first run (5 Dec 2026). A "tomorrow" range with intraday inputs is added to the site only if:
  1. v3's 80% and 90% ranges hold no more than 0.5 points less often than v2's (the shortfall from 80% that both
     models showed at 5-60 days is a separate drift, fixed separately; this test isolates the intraday inputs);
  2. v3's interval score at 80% (width plus a penalty for each miss, lower is better) is lower than v2's;
  3. better in at least 6 of the 8 test years;
  4. the week-by-week gain has a Newey-West t of 2 or more.
If the rule is not met, a tomorrow range can still be added later from v2 alone; this test only decides whether the
intraday inputs go into it. Results are published whatever they are.

Output: results/<time>_ranges_tomorrow/summary.json and by_year.csv, and a table on screen.
"""
import json
import time
from datetime import datetime

import pandas as pd

from scripts.range_intraday_test import HAR, intraday_measures, run_horizon
from src.config import ROOT, path
from src.models import vol_ranges as vr

H = 1
RULE = {"max_coverage_loss": 0.005, "years_better": 6, "min_t": 2.0}
T0 = time.time()


def step(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:4.1f} min] {msg}", flush=True)


def main() -> None:
    f_iv = path("clean") / "intraday_rv.parquet"
    if not f_iv.exists():
        raise SystemExit("data/clean/intraday_rv.parquet is missing: run python -m src.ingest.alpaca_intraday --combine first.")
    step("1/6 Reading prices (about 4 million stock-days)")
    u = pd.read_csv(ROOT / "config" / "universe.csv", parse_dates=["start", "end"])
    u = u[u["type"] == "stock"]
    cols = ["ticker", "date", "open", "high", "low", "close", "adj_close"]
    allpx = pd.read_parquet(path("clean") / "prices.parquet", columns=cols)
    allpx = allpx[(allpx[cols[2:]] > 0).all(axis=1)]
    px = allpx[allpx["ticker"].isin(u["ticker"])].sort_values(["ticker", "date"]).reset_index(drop=True)
    spy = allpx[allpx["ticker"] == "SPY"].sort_values("date")
    step(f"2/6 Earnings dates and each stock's typical earnings move ({px['ticker'].nunique()} stocks)")
    ev = pd.read_parquet(path("clean") / "sec_events.parquet")
    est, et = vr.expected_earnings(ev), vr.earnings_typical(px, ev)
    step("3/6 Daily volatility measures for every stock and day (the longest step, about 5-10 minutes)")
    f = vr.features(px, spy)
    step("4/6 Intraday volatility measures from the 5-minute bars")
    har = intraday_measures(pd.read_parquet(f_iv, columns=["date", "ticker", "n", "rv", "rv_down"]))
    step("5/6 Weekly forecast rows (Wednesday -> Thursday)")
    m = vr.panel(f, u, est, H, et).merge(har, on=["ticker", "date"], how="inner").dropna(subset=HAR)
    m = m[(m[HAR] > 0).all(axis=1)].reset_index(drop=True)
    step(f"6/6 Fitting and scoring v2 and v3 for each test year 2017-2024 ({len(m):,} rows)")
    s, by_year = run_horizon(m, H)
    step("done")
    s["passes"] = {                                    # this test's own rule (see above), not the 5/20/60-day one
        "coverage": bool(s["v3"]["held80"] >= s["v2"]["held80"] - RULE["max_coverage_loss"]
                         and s["v3"]["held90"] >= s["v2"]["held90"] - RULE["max_coverage_loss"]),
        "interval_score_lower": bool(s["v3"]["interval_score80"] < s["v2"]["interval_score80"]),
        "years_better": bool(s["years_better"] >= RULE["years_better"]),
        "paired_t": bool(s["paired_t"] >= RULE["min_t"])}
    s["passes"]["all"] = all(s["passes"].values())
    print(f"\nTomorrow's range (1 trading day), {s['forecasts']:,} forecasts ({s['first']} to {s['last']}):\n"
          f"  80% range held   v2 {s['v2']['held80']:.1%}   v3 {s['v3']['held80']:.1%}\n"
          f"  90% range held   v2 {s['v2']['held90']:.1%}   v3 {s['v3']['held90']:.1%}\n"
          f"  80% width        v2 {s['v2']['width80']:.2%}   v3 {s['v3']['width80']:.2%}   ({s['narrower80']:+.1%} narrower)\n"
          f"  90% width        v2 {s['v2']['width90']:.2%}   v3 {s['v3']['width90']:.2%}   ({s['narrower90']:+.1%} narrower)\n"
          f"  typical (median) stock-week: 80% width {s['median_narrower80']:+.1%} narrower, 90% {s['median_narrower90']:+.1%}\n"
          f"  interval score 80%: v3 better in {s['years_better']} of {s['years']} years, paired t {s['paired_t']:.2f}\n"
          f"  rule: {'PASS' if s['passes']['all'] else 'not met'} {s['passes']}", flush=True)
    print("\n" + by_year[["year", "n", "v2_held80", "v3_held80", "v2_width80", "v3_width80", "v2_is80", "v3_is80"]]
          .round(4).to_string(index=False))
    out_dir = path("results") / f"{datetime.now():%Y%m%d_%H%M}_ranges_tomorrow"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"rule": RULE | {"text": __doc__.split("Rule, fixed")[1].split("Output:")[0].strip()},
               "inputs_added": HAR, "horizon_days": H, "result": s, "add_tomorrow_range_with_intraday": s["passes"]["all"]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    by_year.to_csv(out_dir / "by_year.csv", index=False)
    verdict = "ADD a tomorrow range with intraday inputs" if s["passes"]["all"] else "no gain from intraday inputs for tomorrow's range"
    print(f"\nVerdict by the rule fixed beforehand: {verdict}. Saved to {out_dir}")


if __name__ == "__main__":
    main()

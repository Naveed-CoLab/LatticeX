"""Compare a candidate model with the model in use on days neither was trained on (the "shadow" test).

    python -m scripts.shadow models\\candidates\\latticeiq_v1.1-long.npz
    python -m scripts.shadow <candidate.npz> --since 2026-11-16

Both models were trained on the research data, which ends on 5 Nov 2026. For every trading day since --since
(default 16 Nov, when the daily log began) both rank today's S&P 500 members with the same code and today's
corrected prices; each day's ranking is scored once its 5-, 20- or 60-day window has ended, exactly like the
live track record. Run it again any day: more windows end, the comparison grows. Nothing on the site changes.

Read it carefully: a few weeks of live data are far too few to decide anything (the 2012-2024 tests used 650
weeks). This is a check that the candidate behaves as it did in the tests, and in two or three months, together
with the longer test years, a real second opinion. Daily ranks are saved in data/live/shadow/.
"""
import argparse

import numpy as np
import pandas as pd

from src.config import ROOT, load_settings
from src.eval.metrics import nw_tstat
from src.models import production as prod
from src.models.versions import model_id

OUT = ROOT / "data" / "live" / "shadow"


def outcomes(ranks: pd.DataFrame, ext: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """Excess log return over each row's horizon, only where the window has ended."""
    adj = ext.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()
    cal = adj.index[adj[benchmark].notna()]
    pos = {d: i for i, d in enumerate(cal)}
    rows = []
    for (d, h), g in ranks.groupby(["date", "horizon"]):
        i = pos.get(d)
        if i is None or i + h >= len(cal):
            continue
        e = cal[i + h]
        r = np.log(adj.loc[e, g["ticker"]].to_numpy() / adj.loc[d, g["ticker"]].to_numpy())
        m = np.log(adj.at[e, benchmark] / adj.at[d, benchmark])
        rows.append(g.assign(excess=r - m))
    return pd.concat(rows, ignore_index=True).dropna(subset=["excess"]) if rows else pd.DataFrame()


def summary(o: pd.DataFrame) -> dict:
    ic = o.groupby("date")[["pct", "excess"]].apply(lambda d: d["pct"].corr(d["excess"].rank()))
    top, bot = o[o["pct"] > 0.8], o[o["pct"] <= 0.2]
    return {"ic": ic, "hit": float(((o["pct"] > 0.5) == (o["excess"] > 0)).mean()),
            "top": float((top["excess"] > 0).mean()), "bottom": float((bot["excess"] > 0).mean())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--since", default="2026-11-16")
    a = ap.parse_args()
    s = load_settings()
    cur, _ = prod.load()
    cand, _ = prod.load(a.candidate)
    if cur is None or cand is None:
        raise SystemExit("Need both the model in use (models/latticeiq_v1.npz) and the candidate file.")
    print(f"In use: {model_id(cur)} (learned to {cur['trained_through']}); candidate: {model_id(cand)} (learned to {cand['trained_through']})")
    if cand["trained_through"] >= a.since or cur["trained_through"] >= a.since:
        print("WARNING: a model learned from data on or after --since; those days are not a fair test for it.")
    A, B = prod.rank_history(None, a.since), prod.rank_history(a.candidate, a.since)
    OUT.mkdir(parents=True, exist_ok=True)
    B.to_csv(OUT / f"{model_id(cand)}.csv", index=False)
    A.to_csv(OUT / f"{model_id(cur)}.csv", index=False)
    ext = prod.extended_prices()
    oa, ob = outcomes(A, ext, s["benchmark"]), outcomes(B, ext, s["benchmark"])
    print(f"Days ranked since {a.since}: {A['date'].nunique()} (to {A['date'].max():%d %b %Y})\n")
    rows = []
    for h in sorted(set(A["horizon"])):
        x, y = oa[oa["horizon"] == h] if len(oa) else oa, ob[ob["horizon"] == h] if len(ob) else ob
        if x.empty or y.empty:
            rows.append({"horizon": f"{h} days", "days scored": 0, "note": "no window has ended yet"})
            continue
        sx, sy = summary(x), summary(y)
        d = (sy["ic"] - sx["ic"]).dropna()
        rows.append({"horizon": f"{h} days", "days scored": len(d), "v1.0 rank IC": round(sx["ic"].mean(), 4),
                     "candidate rank IC": round(sy["ic"].mean(), 4), "gain": round(d.mean(), 4),
                     "paired t": round(nw_tstat(d.values, max(h - 1, 0)), 2) if len(d) > 2 and d.std() > 0 else None,
                     "days better": f"{int((d > 0).sum())} of {len(d)}",
                     "hit v1.0 / cand": f"{sx['hit']:.1%} / {sy['hit']:.1%}",
                     "top fifth beat SPY": f"{sx['top']:.1%} / {sy['top']:.1%}"})
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nOverlapping windows make neighbouring days nearly the same test, so a few weeks count as very few "
          "independent results. Treat this as a running check, not a verdict.")

"""How each 1-10 score did in the walk-forward test: the record shown next to a stock's score on the dashboard.

    python -m scripts.rank_scores                       v1.0 (runs named *_fund_sect)
    python -m scripts.rank_scores --tag fund_sect_long_x12    v1.2 (long-term + six inputs)

Score = the stock's rank among all members on a date, in tenths (10 = ranked highest by v1.0). For each score and
horizon, from the v1.0 walk-forward runs on 2012-2024 (results/*_real_stock_h<h>_fund_sect/predictions.parquet):
share of forecasts that beat SPY over the window, and the average excess return. Averages are taken per date first,
so every week counts once. Writes rank_scores_h<h>.csv next to each run (small, committed).
"""
import numpy as np
import pandas as pd

from src.config import path


def score_of(pct: pd.Series) -> pd.Series:
    """Rank as a fraction (1.0 = highest) -> score 1..10. Shared with the dashboard."""
    return np.ceil(pct * 10).clip(1, 10).astype(int)


def table(pred: pd.DataFrame) -> pd.DataFrame:
    p = pred[pred["model"] == "mlp"].copy()
    p["score"] = score_of(p.groupby("date")["y_raw"].rank(pct=True))
    d = (p.groupby(["date", "score"])["y_true"]
         .agg(beat=lambda s: float((s > 0).mean()), excess="mean").reset_index())
    t = d.groupby("score").agg(beat_spy=("beat", "mean"), mean_excess=("excess", "mean"), dates=("date", "nunique"))
    t["forecasts"] = p.groupby("score").size()
    t["first"], t["last"] = f"{p['date'].min():%Y-%m-%d}", f"{p['date'].max():%Y-%m-%d}"
    return t.reset_index()


def groups(pred: pd.DataFrame) -> pd.DataFrame:
    """Share of forecasts that beat SPY in each fifth of the ranking (the rank_groups_h<h>.csv the site reads)."""
    p = pred[pred["model"] == "mlp"].copy()
    q = p.groupby("date")["y_raw"].rank(pct=True)
    p["rank_group"] = pd.cut(q, [0, 0.2, 0.4, 0.6, 0.8, 1.0], labels=["bottom 20%", "20-40%", "40-60%", "60-80%", "top 20%"])
    return p.groupby("rank_group", observed=True)["y_true"].agg(
        n_forecasts="size", share_beating_spy=lambda s: float((s > 0).mean()), mean_excess_return="mean",
        median_excess_return="median").reset_index()


def main(tag: str = "fund_sect") -> None:
    for h in (5, 20, 60):
        runs = [r for r in sorted(path("results").glob(f"*_real_stock_h{h}_{tag}")) if (r / "predictions.parquet").exists()]
        if not runs:
            print(f"{h} days: no walk-forward run *_h{h}_{tag} with predictions in results/")
            continue
        pred = pd.read_parquet(runs[-1] / "predictions.parquet")
        t = table(pred)
        t.to_csv(runs[-1] / f"rank_scores_h{h}.csv", index=False)
        g = runs[-1] / f"rank_groups_h{h}.csv"
        if not g.exists():
            groups(pred).to_csv(g, index=False)
        lo, hi = t.iloc[0], t.iloc[-1]
        print(f"{h:>2} days ({runs[-1].name}): score 1 beat SPY {lo['beat_spy']:.1%}, score 10 {hi['beat_spy']:.1%}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="fund_sect", help="run name ending: fund_sect (v1.0), fund_sect_long_x12 (v1.2)")
    main(ap.parse_args().tag)

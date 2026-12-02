"""Split a run's results by company size, sector, market mood and trend; or compare two runs group by group.
See src/eval/breakdown.py.

    python -m scripts.breakdown results\\<run>
    python -m scripts.breakdown results\\<run_a> results\\<run_b>            B minus A, per group
    python -m scripts.breakdown results\\<run> --model mlp                   (default: mlp, else the first model)

Writes breakdown.csv into the run folder (or paired_vs_<run_a>.csv into run B's folder). Needs the price file
the run used (data/clean/prices.parquet; for a holdout run the same). Runs on the PC in a minute or two.
"""
import argparse
import json
from pathlib import Path

import math
import pandas as pd

from src.config import ROOT, load_settings, path
from src.eval import breakdown as bd


def _load(run: Path, model: str | None):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    p = pd.read_parquet(run / "predictions.parquet")
    m = model or ("mlp" if "mlp" in set(p["model"]) else p["model"].iloc[0])
    return cfg, p[p["model"] == m].drop(columns="model"), m


def _sectors() -> dict:
    f = ROOT / "data" / "live" / "companies.json"
    if not f.exists():
        return {}
    from scripts.export_dashboard import sic_sector
    raw = json.loads(f.read_text(encoding="utf-8"))
    return {t: sic_sector(v.get("sic"), t) for t, v in raw.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--model")
    a = ap.parse_args()
    s = load_settings()
    runs = [Path(r) for r in a.runs]
    cfg, preds, m = _load(runs[0], a.model)
    h = int(cfg["horizon"])
    lags = max(math.ceil(h / s["eval_step"]) - 1, 0)
    prices = pd.read_parquet(path("clean") / "prices.parquet", columns=["date", "ticker", "close", "adj_close", "volume"])
    sectors = _sectors()
    pd.set_option("display.width", 180)
    la = bd.label(preds, prices, s["benchmark"], h, sectors)
    if len(runs) == 1:
        t = bd.breakdown(la, lags)
        t.to_csv(runs[0] / "breakdown.csv", index=False)
        print(f"{runs[0].name}, model {m}, {h} days\n")
        print(t.round(4).to_string(index=False))
        print(f"\nSaved {runs[0] / 'breakdown.csv'}")
    else:
        cfg_b, preds_b, _ = _load(runs[1], a.model)
        if int(cfg_b["horizon"]) != h:
            raise SystemExit("The two runs have different horizons.")
        lb = bd.label(preds_b, prices, s["benchmark"], h, sectors)
        t = bd.paired(la, lb, lags)
        f = runs[1] / f"paired_vs_{runs[0].name}.csv"
        t.to_csv(f, index=False)
        print(f"{runs[1].name} minus {runs[0].name}, model {m}, {h} days (paired t about 2 or more = clearly more than chance)\n")
        print(t.round(4).to_string(index=False))
        print(f"\nSaved {f}")

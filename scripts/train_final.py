"""Train the model for daily use and save it (once; repeat every month or quarter).

    python -m scripts.train_final                    all three horizons, exactly the tested v1.0 recipe
    python -m scripts.train_final --horizons 20      one horizon
    python -m scripts.kaggle_cloud final-model       the same on Kaggle's GPU (about 15 minutes); the model file is
                                                     copied to models\\ on your PC when it finishes

Needs PyTorch (Kaggle has it; on a PC: pip install torch). Scoring afterwards does not need it.
See src/models/production.py.
"""
import argparse

from src.models.production import train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+")
    ap.add_argument("--train-step", type=int, default=1, help="use every Nth day (1 = the tested recipe; 5 = quick trial)")
    ap.add_argument("--long-term", action="store_true", help="the v1.1 candidate: add the 3- and 5-year trend inputs")
    ap.add_argument("--extra", action="store_true", help="add the six more price inputs; with --long-term this is v1.2")
    ap.add_argument("--out", help="save here instead of models/latticeiq_v1.npz (a candidate never replaces the model in use)")
    ap.add_argument("--since", help="use prices from this date only, e.g. 2016-01-01 (quick trial; the full run needs about 8 GB of memory)")
    a = ap.parse_args()
    from pathlib import Path
    name = "v1.2" if a.long_term and a.extra else "v1.1-long" if a.long_term else "v1.1-extra" if a.extra else None
    out = Path(a.out) if a.out else (Path(f"models/candidates/latticeiq_{name}.npz") if name else None)
    train(a.horizons, a.train_step, since=a.since, long_term=a.long_term, file=out, extra=a.extra)

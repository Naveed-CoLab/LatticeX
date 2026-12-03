"""Model versions: a retrained model replaces the one in use only after it passes checks, and can be undone.

    python -m scripts.model_versions list                 the model in use, candidates waiting, and the history
    python -m scripts.model_versions check <file>         run the checks on a candidate (add --today to also
                                                          rank today's stocks with it and compare; needs the data)
    python -m scripts.model_versions promote <file>       check, keep a copy of the current model, put the candidate in use
    python -m scripts.model_versions rollback             go back to the model used before the last promote

Monthly routine: `python -m scripts.kaggle_cloud final-model` retrains on everything up to the latest close; the
download lands in models/candidates/ (it never overwrites the model in use), then `promote` it.

Checks (all must pass; --force skips them and is written into the history):
  same inputs      the candidate uses the same feature list and horizons as the model in use
  newer data       it learned from data at least as recent as the model in use
  skill            for every horizon its rank skill on its latest years (val_ic) is above zero and not more than
                   0.01 below the model in use (the recipe is fixed, so a large drop means bad data, not bad luck)
  sane outputs     its forward pass on random inputs gives finite, varied scores
  agreement        (--today) its ranking of today's stocks correlates at least 0.5 with the model in use; a
                   retrain on one more month of data should move ranks a little, not reshuffle them

Every version in use is kept in models/archive/<id>.npz and logged in models/history.json. Nothing is deleted.
"""
import json
import shutil

import numpy as np
import pandas as pd

from src.config import ROOT
from src.models import production as prod

DIR = ROOT / "models"
CANDIDATES, ARCHIVE, HISTORY = DIR / "candidates", DIR / "archive", DIR / "history.json"
MAX_IC_DROP, MIN_AGREEMENT = 0.01, 0.5


def model_id(meta: dict) -> str:
    """v1.0-2026-11-27-c20261201T0412: version, last date learned from, when it was trained."""
    if meta.get("id"):
        return meta["id"]
    c = pd.Timestamp(meta.get("created", "1970-01-01")).strftime("%Y%m%dT%H%M")
    return f"v{meta.get('version', '?')}-{meta.get('trained_through', '?')}-c{c}"


def history() -> list:
    return json.loads(HISTORY.read_text(encoding="utf-8")) if HISTORY.exists() else []


def _log(entry: dict) -> None:
    h = history() + [{"at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), **entry}]
    DIR.mkdir(parents=True, exist_ok=True)
    HISTORY.write_text(json.dumps(h, indent=1), encoding="utf-8")


def check(candidate, current=None, today: bool = False) -> list:
    """-> [(name, passed, detail)]. current: the model file in use (default production.MODEL)."""
    cm, cn = prod.load(candidate)
    if cm is None:
        return [("readable", False, f"{candidate} not found")]
    om, on = prod.load(current or prod.MODEL)
    out = []
    if om is None:
        out.append(("first model", True, "no model in use yet; nothing to compare with"))
    else:
        upgrade = cm.get("version") != om.get("version")             # a new version may change the inputs on purpose
        same = (cm["features"] == om["features"] or upgrade) and set(cm["horizons"]) == set(om["horizons"])
        out.append(("same inputs" if not upgrade else "new version", same, f"{len(cm['features'])} features, horizons {sorted(int(h) for h in cm['horizons'])}"
                    + ("" if same else f" vs {len(om['features'])} features, horizons {sorted(int(h) for h in om['horizons'])}")))
        out.append(("newer data", cm["trained_through"] >= om["trained_through"],
                    f"learned to {cm['trained_through']} (in use: {om['trained_through']})"))
    for h, v in sorted(cm["horizons"].items(), key=lambda x: int(x[0])):
        old = om["horizons"].get(h, {}).get("val_ic") if om else None
        ok = v["val_ic"] > 0 and (old is None or v["val_ic"] >= old - MAX_IC_DROP)
        out.append((f"skill {h}d", ok, f"val_ic {v['val_ic']:+.4f}" + (f" (in use {old:+.4f})" if old is not None else "")))
    X = np.random.default_rng(0).normal(size=(500, len(cm["features"])))
    X[::7, ::3] = np.nan                                            # the model must cope with empty inputs
    sane = all(np.isfinite(s).all() and np.std(s) > 0 for s in (prod.forward(m, X) for m in cn.values()))
    out.append(("sane outputs", bool(sane), "finite and varied on 500 random rows"))
    if today and om is not None:
        a, b = prod.score(verbose=False, file=current or prod.MODEL, write=False), prod.score(verbose=False, file=candidate, write=False)
        for h in sorted(cm["horizons"], key=int):
            x = pd.Series({t: v[h][1] for t, v in a["stocks"].items() if h in v})
            y = pd.Series({t: v[h][1] for t, v in b["stocks"].items() if h in v}).reindex(x.index)
            r = float(x.corr(y, method="spearman"))
            out.append((f"agreement {h}d", r >= MIN_AGREEMENT, f"rank correlation with the model in use {r:.2f} on {a['asof']}"))
    return out


def promote(candidate, force: bool = False, today: bool = False) -> bool:
    res = check(candidate, today=today)
    for name, ok, why in res:
        print(f"  {'pass' if ok else 'FAIL'}  {name:<14} {why}")
    if not all(ok for _, ok, _ in res) and not force:
        print("Not promoted. The model in use is unchanged.")
        return False
    meta, _ = prod.load(candidate)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    old, _ = prod.load()
    if old is not None:
        keep = ARCHIVE / f"{model_id(old)}.npz"
        if not keep.exists():
            shutil.copy2(prod.MODEL, keep)
    new = ARCHIVE / f"{model_id(meta)}.npz"
    if not new.exists():
        shutil.copy2(candidate, new)
    if old is not None and old.get("version") != meta.get("version"):     # a new version: keep the old one ranked and selectable
        prod.COMPARE.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prod.MODEL, prod.COMPARE / f"{model_id(old)}.npz")
    shutil.copy2(candidate, prod.MODEL)
    _log({"action": "promote", "id": model_id(meta), "previous": model_id(old) if old else None, "forced": bool(force),
          "checks": [[n, bool(o), w] for n, o, w in res]})
    print(f"In use now: {model_id(meta)}" + (f" (previous {model_id(old)} kept in models/archive)" if old else "")
          + ". The dashboard re-ranks with it on its next update.")
    return True


def rollback() -> bool:
    """Back to the model that was in use before the current one was promoted (repeat to go further back)."""
    cur, _ = prod.load()
    cid = model_id(cur) if cur else None
    prev = next((e.get("previous") for e in reversed(history()) if e.get("action") == "promote" and e.get("id") == cid), None)
    if not prev or not (ARCHIVE / f"{prev}.npz").exists():
        print("Nothing to go back to: no earlier model in models/archive for the model in use.")
        return False
    shutil.copy2(ARCHIVE / f"{prev}.npz", prod.MODEL)
    _log({"action": "rollback", "id": prev, "from": cid})
    print(f"In use now: {prev} (was {cid}). The dashboard re-ranks with it on its next update.")
    return True

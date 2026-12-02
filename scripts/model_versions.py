"""Check, promote and roll back saved ranking models. See src/models/versions.py.

    python -m scripts.model_versions list
    python -m scripts.model_versions check models\\candidates\\<file>.npz [--today]
    python -m scripts.model_versions promote models\\candidates\\<file>.npz [--today] [--force]
    python -m scripts.model_versions rollback
"""
import argparse
from pathlib import Path

from src.models import production as prod
from src.models import versions as v

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "check", "promote", "rollback"])
    ap.add_argument("file", nargs="?")
    ap.add_argument("--today", action="store_true", help="also rank today's stocks with both models and compare (slower)")
    ap.add_argument("--force", action="store_true", help="promote even if a check fails (recorded in the history)")
    a = ap.parse_args()
    if a.cmd in ("check", "promote") and not a.file:
        ap.error(f"{a.cmd} needs the candidate file, e.g. models\\candidates\\latticeiq_v1_....npz")
    if a.cmd == "list":
        meta, _ = prod.load()
        print(f"In use: {v.model_id(meta) if meta else 'none yet'}")
        cands = sorted(v.CANDIDATES.glob("*.npz")) if v.CANDIDATES.exists() else []
        for f in cands:
            m, _ = prod.load(f)
            print(f"  candidate {f.relative_to(v.DIR.parent)}  ({v.model_id(m)})")
        for e in v.history()[-10:]:
            print(f"  {e['at']}  {e['action']:<8} {e['id']}" + (" (forced)" if e.get("forced") else ""))
    elif a.cmd == "check":
        res = v.check(Path(a.file), today=a.today)
        for name, ok, why in res:
            print(f"  {'pass' if ok else 'FAIL'}  {name:<14} {why}")
        print("All checks passed." if all(ok for _, ok, _ in res) else "Some checks failed.")
    elif a.cmd == "promote":
        v.promote(Path(a.file), force=a.force, today=a.today)
    else:
        v.rollback()

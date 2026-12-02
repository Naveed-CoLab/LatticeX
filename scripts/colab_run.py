"""Run several experiments side by side on one machine (Google Colab A100, or any PC with enough memory).

    python -m scripts.colab_run                         the newest standard set (v12), as many at once as memory allows
    python -m scripts.colab_run --set v11               the 2 Dec set (insiders, 8-K, windows, long-term)
    python -m scripts.colab_run --workers 3             at most 3 at once
    python -m scripts.colab_run --jobs "--horizon 5" "--horizon 5 --long-term"     your own list (added to BASE)
    python -m scripts.colab_run --compare               only print the comparison of finished runs with v1.0

Each job is one `python -m scripts.run_experiment ...` in its own process with the GPU switched on
(LATTICEIQ_DEVICE=cuda). The neural net is small, so one GPU serves several runs at once; what limits how many
run together is memory: building the panel takes about 9 GB per run. Every run writes its own results folder
(results/<date>_<tag>/) and log (results/colab_logs/), so a stopped session loses only the runs in progress.

At the end it prints each run against the v1.0 run of the same horizon: rank IC, the paired date-by-date gain
with its t (about 2 or more = clearly more than chance) and in how many years it was better.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "--data real --fundamentals --sectors --models mlp"
JOBS = [
    "--horizon 20",                                     # v1.0, the baseline every run is compared with
    "--horizon 20 --insiders",
    "--horizon 20 --events",
    "--horizon 20 --long-term --insiders --events",
    "--horizon 20 --window-years 5",
    "--horizon 20 --window-years 8",
    "--horizon 5", "--horizon 5 --long-term",           # the 5- and 60-day checks for the long-term inputs
    "--horizon 60", "--horizon 60 --long-term",
]
# v1.2 batch (3 Dec 2026): six more price inputs, a small fixed tuning grid, and both with the long-term inputs
V12 = [
    "--horizon 20",                                     # v1.0 again in the same session, for the paired comparison
    "--horizon 20 --extra",
    "--horizon 20 --tune",
    "--horizon 20 --long-term --extra",
    "--horizon 20 --long-term --extra --tune",
    "--horizon 5", "--horizon 5 --long-term --extra",
    "--horizon 60", "--horizon 60 --long-term --extra",
]
SETS = {"v11": JOBS, "v12": V12}
GB_PER_RUN = 9.0


def memory_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return 16.0


def gpu() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip() or "none"
    except (OSError, subprocess.SubprocessError):
        return "none"


def check_data(jobs: list) -> None:
    need = {"prices.parquet", "fundamentals.parquet"}
    if any("--insiders" in j for j in jobs):
        need.add("insider_trades.parquet")
    if any("--events" in j for j in jobs) or any("--insiders" in j for j in jobs):
        need.add("sec_events.parquet")
    if any("--extra" in j for j in jobs) and not (ROOT / "data" / "clean" / "companies.json").exists():
        print("note: data/clean/companies.json is missing, so the industry-momentum input stays empty. Copy it from "
              "D:\\Lattice IQ\\data\\live\\companies.json to the same Drive folder as the other files.")
    missing = [n for n in sorted(need) if not (ROOT / "data" / "clean" / n).exists()]
    if missing:
        raise SystemExit(f"Missing in data/clean: {', '.join(missing)}. Copy them from the PC (data\\clean) to the "
                         "Drive folder the notebook links, then run again.")


def run_all(jobs: list, workers: int) -> list:
    logs = ROOT / "results" / "colab_logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "LATTICEIQ_DEVICE": "cuda", "PYTHONUNBUFFERED": "1",
           "OMP_NUM_THREADS": str(max(1, (os.cpu_count() or 4) // workers))}
    queue, running, done = list(enumerate(jobs)), [], []
    t0 = time.time()
    while queue or running:
        while queue and len(running) < workers:
            i, j = queue.pop(0)
            log = logs / f"job{i:02d}_{j.replace('--', '').replace(' ', '_').strip('_')}.log"
            cmd = [sys.executable, "-m", "scripts.run_experiment", *f"{BASE} {j}".split()]
            running.append((i, j, log, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)))
            print(f"[{(time.time() - t0) / 60:5.1f} min] started  {j}", flush=True)
        time.sleep(20)
        for item in list(running):
            i, j, log, p = item
            if p.poll() is not None:
                running.remove(item)
                tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or [""]
                ok = p.returncode == 0
                done.append((j, ok, log))
                print(f"[{(time.time() - t0) / 60:5.1f} min] {'finished' if ok else 'FAILED  '} {j}" +
                      ("" if ok else f"  -> see {log.name}: {tail[0][:160]}"), flush=True)
    return done


def compare() -> None:
    """Every finished run against the newest v1.0 run of the same horizon (same machine type is best)."""
    import json
    import math

    import pandas as pd

    from src.config import load_settings
    from src.eval import breakdown as bd
    s = load_settings()
    runs = [d for d in sorted((ROOT / "results").glob("*_real_stock_h*")) if (d / "predictions.parquet").exists()
            and not d.name.endswith("_HOLDOUT")]
    if not runs:
        print("No finished runs in results/ yet.")
        return
    rows = []
    for h in (5, 20, 60):
        base = [d for d in runs if d.name.endswith(f"_real_stock_h{h}_fund_sect")]
        if not base:
            continue
        b = base[-1]
        lags = max(math.ceil(h / s["eval_step"]) - 1, 0)
        pb = pd.read_parquet(b / "predictions.parquet")
        pb = pb[pb["model"] == "mlp"].drop(columns="model")
        for d in runs:
            if f"_h{h}_" not in d.name + "_" or d == b:
                continue
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            if int(cfg["horizon"]) != h:
                continue
            p = pd.read_parquet(d / "predictions.parquet")
            p = p[p["model"] == "mlp"].drop(columns="model")
            r = bd.paired(pb, p, lags).set_index(["split", "group"]).loc[("all", "all")]
            rows.append({"horizon": h, "run": d.name.split("_real_stock_")[1], "rank_ic": round(r["ic_b"], 4),
                         "v1.0": round(r["ic_a"], 4), "gain": round(r["diff"], 4), "paired_t": round(r["paired_t"], 2),
                         "years_better": r["years_better"]})
    # tuning is judged against the same inputs without tuning
    for d in runs:
        if not d.name.endswith("_tune"):
            continue
        tag = d.name.split("_real_stock_")[1][:-len("_tune")]
        twin = [x for x in runs if x.name.endswith("_real_stock_" + tag)]
        if not twin:
            continue
        h = int(json.loads((d / "config.json").read_text(encoding="utf-8"))["horizon"])
        lags = max(math.ceil(h / s["eval_step"]) - 1, 0)
        a_, b_ = [pd.read_parquet(x / "predictions.parquet").query("model == 'mlp'").drop(columns="model") for x in (twin[-1], d)]
        r = bd.paired(a_, b_, lags).set_index(["split", "group"]).loc[("all", "all")]
        rows.append({"horizon": h, "run": f"{tag}: tuned vs not", "rank_ic": round(r["ic_b"], 4), "v1.0": round(r["ic_a"], 4),
                     "gain": round(r["diff"], 4), "paired_t": round(r["paired_t"], 2), "years_better": r["years_better"]})
    if rows:
        pd.set_option("display.width", 160)
        print("\nEach run against v1.0 of the same horizon (adopt only with paired t about 2+, better in most years):")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", help="run these instead of the standard set (each is added to the base options)")
    ap.add_argument("--set", choices=sorted(SETS), default="v12", help="which standard set to run (default: the newest)")
    ap.add_argument("--workers", type=int, help="how many runs at once (default: memory / 9 GB, at most 4)")
    ap.add_argument("--compare", action="store_true", help="only compare finished runs")
    a = ap.parse_args()
    if not a.compare:
        jobs = a.jobs or SETS[a.set]
        check_data(jobs)
        mem = memory_gb()
        workers = a.workers or max(1, min(4, int((mem - 4) // GB_PER_RUN)))
        print(f"GPU: {gpu()}; memory {mem:.0f} GB -> {workers} run(s) at once; {len(jobs)} runs: {BASE} + ...", flush=True)
        if gpu() == "none":
            print("No GPU found: the runs will use the CPU (slower). In Colab: Runtime > Change runtime type > A100.")
        done = run_all(jobs, workers)
        print(f"\n{sum(ok for _, ok, _ in done)} of {len(done)} runs finished.")
    compare()

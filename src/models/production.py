"""The model in daily use: train once on everything, save it, score every stock after each close.

    python -m scripts.train_final        train LatticeIQ v1.0 for 5, 20 and 60 days and save it (needs PyTorch;
                                         on Kaggle: python -m scripts.kaggle_cloud final-model)
    python -m scripts.score_today        rank today's stocks with the saved model (the dashboard does this itself)

Training is the slow part and is done once (repeat it every month or quarter). It uses exactly the recipe that
was tested walk-forward: the 44 price, fundamental and sector features and the three-seed neural net, with the
same trust factor k. The only difference is that it learns from every date whose outcome is known, not from
one fold.

Scoring is fast and needs no PyTorch: the saved weights are plain arrays and the forward pass is a few lines of
numpy. It builds today's features with the SAME functions the research code uses, on a recent slice of prices
that is extended with the daily closing prices (src/ingest/live.py).

What is saved: models/latticeiq_v1.npz (not committed). What scoring writes: data/live/rank.json for the
dashboard and one file per day in data/live/forecasts/, so every forecast is on record before its outcome
is known.
"""
import json
import time

import numpy as np
import pandas as pd

from src.config import ROOT, load_settings, path

MODEL = ROOT / "models" / "latticeiq_v1.npz"
RANK = ROOT / "data" / "live" / "rank.json"
LOG = ROOT / "data" / "live" / "forecasts"
VERSION = "1.0"
COMPARE = ROOT / "models" / "compare"   # other models ranked every day and offered in the site's model menu
LONG_DAYS = 2300             # calendar days of prices when the model uses the 3- and 5-year trend inputs
RECENT_DAYS = 900            # calendar days of prices used for scoring (the longest feature looks back one year)


# ---------- the saved model ----------
def export_mlp(model) -> list:
    """MLPSeeds -> [{W: [...], b: [...], mu, sd}, ...] as numpy arrays (one entry per random seed)."""
    out = []
    for m in model.members:
        sd = {k: v.detach().cpu().numpy() for k, v in m.net.state_dict().items()}
        keys = sorted({k.split(".")[0] for k in sd}, key=int)
        out.append({"W": [sd[f"{k}.weight"] for k in keys], "b": [sd[f"{k}.bias"] for k in keys],
                    "mu": float(m.mu), "sd": float(m.sd)})
    return out


def forward(members: list, X: np.ndarray) -> np.ndarray:
    """The neural net's forecast in plain numpy: missing inputs count as 0 (an average stock), two hidden
    layers with ReLU, scaled back to return units, averaged over the seeds."""
    x = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
    outs = []
    for m in members:
        a = x
        for j, (W, b) in enumerate(zip(m["W"], m["b"])):
            a = a @ W.T + b
            if j < len(m["W"]) - 1:
                a = np.maximum(a, 0.0)
        outs.append(a[:, 0] * m["sd"] + m["mu"])
    return np.mean(outs, axis=0)


def save(nets: dict, meta: dict, file=None) -> None:
    file = file or MODEL
    arrays = {}
    for h, members in nets.items():
        for i, m in enumerate(members):
            for j, (W, b) in enumerate(zip(m["W"], m["b"])):
                arrays[f"h{h}_m{i}_W{j}"], arrays[f"h{h}_m{i}_b{j}"] = W, b
    meta = {**meta, "scale": {str(h): [[m["mu"], m["sd"]] for m in members] for h, members in nets.items()}}
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, meta=np.array(json.dumps(meta)), **arrays)


def load(file=None) -> tuple:
    """-> (meta, {horizon: members}) or (None, None) if no model has been trained yet."""
    file = file or MODEL
    if not file.exists():
        return None, None
    z = np.load(file, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    nets = {}
    for h, scales in meta["scale"].items():
        nets[int(h)] = []
        for i, (mu, sd) in enumerate(scales):
            n = len([k for k in z.files if k.startswith(f"h{h}_m{i}_W")])
            nets[int(h)].append({"W": [z[f"h{h}_m{i}_W{j}"] for j in range(n)], "b": [z[f"h{h}_m{i}_b{j}"] for j in range(n)],
                                 "mu": mu, "sd": sd})
    return meta, nets


# ---------- training (once) ----------
def train(horizons=None, train_step: int = 1, verbose: bool = True, since: str | None = None,
          long_term: bool = False, file=None, extra: bool = False) -> dict:
    """since: use prices from this date only (a quick trial on a small machine; the real model uses everything.
    The full run needs about 8 GB of memory, which is why it runs on Kaggle).
    long_term: the v1.1 candidate (adds the 3- and 5-year trend inputs). file: where to save (default: the model
    in use, models/latticeiq_v1.npz; a candidate goes to models/candidates/ or a folder you name).
    extra: the six more price inputs (src/features/extra.py); with long_term this is v1.2."""
    from scripts.run_experiment import build_panel, fit_shrunk, load_prices
    from src.folds import eval_dates
    s = load_settings()
    horizons = list(horizons or s["horizons"])
    t0 = time.time()
    prices = load_prices("real", "none", 0, s["benchmark"], verbose)
    if since:
        prices = prices[prices["date"] >= pd.Timestamp(since)].reset_index(drop=True)
    panel, feats = build_panel(prices, s, "real", False, use_fund=True, use_sectors=True, use_long=long_term, use_extra=extra)
    panel = panel[panel["asset"] == "stock"].reset_index(drop=True)
    grid = set(eval_dates(panel["date"], train_step))
    if verbose:
        print(f"Panel: {len(panel):,} rows, {panel['ticker'].nunique()} stocks, {len(feats)} features, "
              f"{panel['date'].min():%Y-%m-%d} to {panel['date'].max():%Y-%m-%d}, built in {time.time() - t0:.0f}s", flush=True)
    nets, per_h = {}, {}
    for h in horizons:
        y = f"y_{h}"
        tr = panel[panel[y].notna() & panel["date"].isin(grid)]
        model, k = fit_shrunk("mlp", tr, y, feats, s)
        nets[h] = export_mlp(model)
        check = float(np.max(np.abs(forward(nets[h], tr[feats].head(2000).values) - model.predict(tr[feats].head(2000)))))
        per_h[str(h)] = {"k": round(float(k), 4), "val_ic": round(float(model.val_ic), 4), "rows": int(len(tr)),
                         "last_target_date": f"{tr['date'].max():%Y-%m-%d}"}
        if verbose:
            print(f"  {h:>2}-day model: {len(tr):,} rows to {tr['date'].max():%Y-%m-%d}, trust k {k:.2f}, "
                  f"rank skill on its latest years {model.val_ic:+.3f}, saved-copy check {check:.1e}  [{time.time() - t0:.0f}s]", flush=True)
        assert check < 1e-4, "the saved copy of the model does not reproduce the trained model"
    version = "1.2" if long_term and extra else "1.1-long" if long_term else "1.1-extra" if extra else VERSION
    meta = {"name": "LatticeIQ", "version": version, "long_term": bool(long_term), "extra": bool(extra), "features": feats, "horizons": per_h, "train_step": train_step, "since": since,
            "trained_through": f"{panel['date'].max():%Y-%m-%d}", "stocks": int(panel["ticker"].nunique()),
            "created": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "recipe": "3-seed MLP (64, 32), price + fundamentals + sector features, target = excess return vs SPY, winsorised"}
    from src.models.versions import model_id
    meta["id"] = model_id(meta)
    save(nets, meta, file)
    if verbose:
        print(f"Saved {file or MODEL}  ({time.time() - t0:.0f}s total)")
    return meta


# ---------- today's prices for scoring ----------
def splice(frozen: pd.DataFrame, live: pd.DataFrame | None) -> pd.DataFrame:
    """Continue each ticker's research price history with the daily closing prices.

    frozen: date, ticker, close (as traded), adj_close, volume, split_factor.   live: date, ticker, close, adj_close, volume.
    The two sources adjust prices on different scales, so they are joined at the last day both have:
      adj_close  continues at the research scale (live value x research / live on the joining day);
      close      continues with the live price. If the two closes differ by more than 5% on the joining day,
                 a split happened since the research data was frozen; it is recorded as a split factor on the
                 first new day, so that market value (price x shares) stays right.
    A ticker with no research history is taken from the live file as it is.
    """
    cols = ["date", "ticker", "close", "adj_close", "volume", "split_factor"]
    if live is None or live.empty:
        return frozen[cols]
    parts, fz = [], {t: g for t, g in frozen.groupby("ticker", sort=False)}
    for t, g in live.groupby("ticker", sort=False):
        g = g.sort_values("date")
        f = fz.get(t)
        if f is None:
            parts.append(g.assign(split_factor=1.0)[cols])
            continue
        common = np.intersect1d(f["date"].values, g["date"].values)
        if len(common) == 0:
            continue                                          # no day in common: cannot be joined safely, keep research only
        c = common.max()
        fr, lr = f[f["date"] == c].iloc[0], g[g["date"] == c].iloc[0]
        new = g[g["date"] > c]
        if new.empty or not (fr["adj_close"] > 0 and lr["adj_close"] > 0 and fr["close"] > 0 and lr["close"] > 0):
            continue
        fz[t] = f[f["date"] <= c]
        ratio = float(fr["close"] / lr["close"])
        ext = pd.DataFrame({"date": new["date"].values, "ticker": t, "close": new["close"].values,
                            "adj_close": new["adj_close"].values * float(fr["adj_close"] / lr["adj_close"]),
                            "volume": new["volume"].values, "split_factor": 1.0})
        if abs(ratio - 1) > 0.05:
            ext.iloc[0, ext.columns.get_loc("split_factor")] = ratio
        parts.append(ext)
    return pd.concat([f[cols] for f in fz.values()] + parts, ignore_index=True)


def extended_prices(days: int | None = None) -> pd.DataFrame:
    from src.ingest import live
    from src.universe import load_universe
    s = load_settings()
    keep = set(load_universe()["ticker"]) | {s["benchmark"]}
    f = path("clean") / "prices.parquet"
    lv = live.load()
    fz_end = pd.read_parquet(f, columns=["date"])["date"].max()
    end = max(fz_end, lv["date"].max()) if lv is not None and len(lv) else fz_end
    start = end - pd.to_timedelta(days or RECENT_DAYS, unit="D")
    # read only the rows needed (the whole file since 2000 takes about 500 MB in memory; a small server has 1 GB)
    fz = pd.read_parquet(f, columns=["date", "ticker", "close", "adj_close", "volume", "split_factor"],
                         filters=[("date", ">=", start), ("ticker", "in", sorted(keep))])
    if lv is not None:
        lv = lv[lv["ticker"].isin(keep) & (lv["date"] >= start)]
    return splice(fz, lv)


# ---------- scoring (every day) ----------
def _panel(meta: dict) -> tuple:
    """Today's features for the model described by meta, built with the research code on the joined prices."""
    from scripts.run_experiment import build_panel
    from src.data.clean import align_to_calendar
    s = load_settings()
    long_term, extra = bool(meta.get("long_term")), bool(meta.get("extra"))
    long_prices = None
    if long_term or extra:
        # the 5-year trend and seasonality need years of prices, but only for those few inputs: they are built from
        # a slim long table, the panel itself from the same recent window as v1.0 (about a third of the memory)
        lp = extended_prices(LONG_DAYS)
        long_prices = align_to_calendar(lp[["date", "ticker", "adj_close", "volume"]], s["benchmark"])
        del lp
    ext = extended_prices()
    prices = align_to_calendar(ext[["date", "ticker", "adj_close", "volume"]], s["benchmark"])
    # every filing, not only recent ones: for some companies the features depend on old filings, and scoring
    # must see exactly what training saw (checked: with all filings the features match to the last digit)
    facts = pd.read_parquet(path("clean") / "fundamentals.parquet")
    panel, feats = build_panel(prices, s, "real", False, use_fund=True, use_sectors=True, use_long=long_term, use_extra=extra,
                               raw_prices=ext[["date", "ticker", "close", "split_factor"]], fundamentals=facts,
                               long_prices=long_prices)
    if feats != meta["features"]:
        raise SystemExit("The saved model was trained on a different feature list than the code builds now. Train it again.")
    return ext, panel[panel["asset"] == "stock"], feats


def rank_history(file=None, since: str = "2026-11-16") -> pd.DataFrame:
    """The model's ranks on every trading day since `since`, as it would have made them after each close
    (date, ticker, horizon, score, pct). Used to compare a candidate with the model in use on days that neither
    was trained on (scripts/shadow.py)."""
    meta, nets = load(file)
    if meta is None:
        raise SystemExit(f"No model at {file or MODEL}")
    _, panel, feats = _panel(meta)
    per_day = panel.groupby("date").size()
    days = per_day[(per_day.index >= pd.Timestamp(since)) & (per_day >= 0.8 * per_day.tail(20).max())].index
    out = []
    for d in days:
        g = panel[panel["date"] == d]
        for h, members in nets.items():
            raw = forward(members, g[feats].values)
            out.append(pd.DataFrame({"date": d, "ticker": g["ticker"].values, "horizon": h, "score": raw,
                                     "pct": pd.Series(raw).rank(pct=True).values}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["date", "ticker", "horizon", "score", "pct"])


def label(meta: dict) -> str:
    """The short name shown on the site and in the forecast log: v1.0, v1.2 ..."""
    return "v" + str(meta.get("version", "1.0")).split("-")[0] if meta.get("version") in ("1.0", "1.2") else "v" + str(meta.get("version", "1.0"))


def score(verbose: bool = True, file=None, write: bool = True) -> dict | None:
    """Rank the current index members for each horizon. Returns the summary written to rank.json, or None
    if there is no trained model yet. file/write=False: score with another saved model (a candidate) and
    write nothing, to compare it with the model in use (src/models/versions.py)."""
    meta, nets = load(file)
    if meta is None:
        if verbose:
            print("No trained model yet (models/latticeiq_v1.npz). Train it once: python -m scripts.kaggle_cloud final-model")
        return None
    t0 = time.time()
    ext, panel, feats = _panel(meta)
    per_day = panel.groupby("date").size()
    asof = per_day[per_day >= 0.8 * per_day.tail(20).max()].index.max()      # the latest day most members have a price
    today = panel[panel["date"] == asof].reset_index(drop=True)
    X = today[feats]
    miss = X.isna().mean(axis=1).to_numpy()
    thin = int((miss > 0.5).sum())
    px = ext[ext["date"] == asof].set_index("ticker")["close"]
    traded = ext[(ext["date"] <= asof) & ext["close"].notna()].groupby("ticker").size()      # days of prices (capped by RECENT_DAYS)
    del ext, panel                                # free before the other models are ranked (small server)
    out = {"asof": f"{asof:%Y-%m-%d}", "n": int(len(today)), "scored": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
           "model": {k: meta[k] for k in ("name", "version", "trained_through", "created", "id") if k in meta},
           "horizons": {}, "stocks": {},
           # per stock: [share of the model's inputs that were empty, days of prices seen]; for the low-confidence note
           "inputs": {t: [round(float(m), 3), int(traded.get(t, 0))] for t, m in zip(today["ticker"], miss)}}
    rows = []
    from src.models import drivers as dr
    out["drivers"] = {}                                                      # per stock and horizon: what moved the rank
    for h, members in nets.items():
        raw = forward(members, X.values)
        names, C = dr.contributions(forward, members, X.values, feats)
        for t, row in zip(today["ticker"], C):
            out["drivers"].setdefault(t, {})[str(h)] = dr.top(names, row)
        k = meta["horizons"][str(h)]["k"]
        pct = pd.Series(raw).rank(pct=True).values                             # 1.0 = ranked highest
        pos = pd.Series(-raw).rank(method="first").astype(int).values          # 1 = ranked highest
        out["horizons"][str(h)] = {"k": k}
        for t, r, p, q in zip(today["ticker"], raw, pct, pos):
            out["stocks"].setdefault(t, {})[str(h)] = [int(q), round(float(p), 4), round(float(k * r), 5)]
            rows.append((f"{asof:%Y-%m-%d}", t, h, float(r), float(p), int(q), len(today), float(k * r), float(px.get(t, np.nan)), label(meta)))
    out["label"] = label(meta)
    if not write:
        return out
    LOG.mkdir(parents=True, exist_ok=True)
    primary = file is None
    pd.DataFrame(rows, columns=["asof", "ticker", "horizon", "score", "pct", "pos", "n", "expected_excess", "close", "model"]).to_csv(
        LOG / (f"{asof:%Y-%m-%d}.csv" if primary else f"{asof:%Y-%m-%d}__{label(meta)}.csv"), index=False)
    if primary:                                   # the models shown side by side on the site, each ranked every day
        others = {}
        for f in sorted(COMPARE.glob("*.npz")) if COMPARE.exists() else []:
            try:
                o = score(verbose=False, file=f, write=True)
            except SystemExit as e:               # e.g. a model whose inputs the code no longer builds
                print(f"Model {f.name} not ranked: {e}")
                continue
            if o and o["label"] != out["label"] and o["asof"] == out["asof"]:
                others[o["label"]] = {k: o[k] for k in ("model", "horizons", "stocks", "drivers")}
        out["others"] = others
        RANK.parent.mkdir(parents=True, exist_ok=True)
        RANK.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    if verbose:
        print(f"Model scores for the close of {asof:%a %d %b %Y}: {len(today)} stocks ranked for {', '.join(str(h) for h in nets)} days "
              f"(model trained on data to {meta['trained_through']})"
              + (f"; {thin} stocks have more than half their inputs missing" if thin else "")
              + (f"; also ranked with {', '.join(out['others'])}" if out.get("others") else "") + f"  [{time.time() - t0:.0f}s]")
    return out

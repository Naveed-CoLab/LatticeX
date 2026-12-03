"""Leakage and sanity tests. Run: pytest -q
These are the 'leakage gate' from the design doc: nothing in Stage C starts until they pass.
"""
import numpy as np
import pandas as pd
import pytest

from scripts.run_experiment import run
from src.data.synthetic import make_prices
from src.eval.metrics import daily_rank_ic, diebold_mariano, hit_rate
from src.features.price import FEATURES, price_features
from src.folds import make_folds
from src.targets import make_targets


@pytest.fixture(scope="module")
def prices():
    return make_prices(n_stocks=20, start="2010-01-01", end="2014-12-31", signal="momentum")


def test_features_ignore_the_future(prices):
    """Scramble every price after a cut-off date: no feature on or before the cut-off may change."""
    cut = pd.Timestamp("2013-06-28")
    rng = np.random.default_rng(1)
    changed = prices.copy()
    late = changed["date"] > cut
    changed.loc[late, "adj_close"] *= rng.uniform(0.5, 1.5, late.sum())
    changed.loc[late, "volume"] *= rng.uniform(0.5, 1.5, late.sum())
    a = price_features(prices).set_index(["date", "ticker"]).sort_index()
    b = price_features(changed).set_index(["date", "ticker"]).sort_index()
    early = a.index.get_level_values("date") <= cut
    pd.testing.assert_frame_equal(a.loc[early, FEATURES], b.loc[early, FEATURES])


def test_target_is_future_excess_return(prices):
    t = make_targets(prices, horizons=(20,))
    wide = prices.pivot(index="date", columns="ticker", values="adj_close")
    d0, d20 = wide.index[100], wide.index[120]
    expected = (np.log(wide.loc[d20, "STK003"] / wide.loc[d0, "STK003"])
                - np.log(wide.loc[d20, "SPY"] / wide.loc[d0, "SPY"]))
    got = t.set_index(["date", "ticker"]).loc[(d0, "STK003"), "y_20"]
    assert got == pytest.approx(expected)
    assert t.set_index(["date", "ticker"]).loc[(d0, "STK003"), "target_end_20"] == d20


def test_folds_have_embargo_and_skip_holdout(prices):
    dates = pd.Series(pd.bdate_range("2004-01-01", "2026-10-30"))
    folds = make_folds(dates, 2012, 2026, embargo_days=60, holdout_start="2025-01-01")
    idx = pd.DatetimeIndex(dates)
    for f in folds:
        gap = idx.get_loc(f.test_start) - idx.get_loc(f.train_end)
        assert gap > 60
        assert f.test_end < pd.Timestamp("2025-01-01")
    assert folds[-1].year == 2024


def test_metrics_basics():
    df = pd.DataFrame({"date": np.repeat(pd.bdate_range("2020-01-01", periods=30), 10),
                       "y_true": np.random.default_rng(0).normal(size=300)})
    perfect = df.assign(y_pred=df["y_true"])
    zero = df.assign(y_pred=0.0)
    assert hit_rate(perfect["y_true"], perfect["y_pred"]) == 1.0
    assert hit_rate(zero["y_true"], zero["y_pred"]) == 0.5
    assert daily_rank_ic(perfect).mean() == pytest.approx(1.0)
    assert daily_rank_ic(zero).mean() == 0.0
    assert diebold_mariano(perfect, zero, lags=0)["dm_stat"] < 0


@pytest.mark.slow
def test_no_skill_on_pure_noise():
    """On random-walk prices a leak-free pipeline cannot predict anything."""
    r = run("synthetic", "none", n_stocks=30, train_step=5, name="pytest_none", verbose=False)
    xgb = r["metrics"].set_index("model").loc["xgboost"]
    assert abs(xgb["ic_tstat_nw"]) < 3, "XGBoost 'predicts' random noise: something is leaking"


@pytest.mark.slow
def test_finds_planted_signal():
    """When a real signal exists, the pipeline must find it."""
    r = run("synthetic", "momentum", n_stocks=30, train_step=5, name="pytest_momentum", verbose=False)
    xgb = r["metrics"].set_index("model").loc["xgboost"]
    assert xgb["rank_ic"] > 0.03 and xgb["ic_tstat_nw"] > 3


def test_membership_filter_respects_dates():
    from src.universe import filter_members
    dates = pd.bdate_range("2010-01-01", "2012-12-31")
    panel = pd.DataFrame([(d, t) for d in dates for t in ["AAA", "BBB", "CCC"]], columns=["date", "ticker"])
    uni = pd.DataFrame({"ticker": ["AAA", "BBB", "BBB"],
                        "start": pd.to_datetime([None, "2010-01-01", "2012-01-01"]),
                        "end": pd.to_datetime(["2011-06-30", "2011-01-01", None])})
    out = filter_members(panel, uni)
    assert out[out.ticker == "AAA"]["date"].max() < pd.Timestamp("2011-06-30")
    bbb = out[out.ticker == "BBB"]["date"]
    assert not ((bbb >= "2011-01-01") & (bbb < "2012-01-01")).any()   # gap between spells
    assert "CCC" not in set(out["ticker"])                              # never a member


def test_macro_features_use_only_published_values():
    from src.features.macro import macro_features
    d = pd.bdate_range("2019-01-01", "2021-12-31")
    months = pd.date_range("2018-01-01", "2021-12-01", freq="MS")
    base = [pd.DataFrame({"series": s, "date": d, "value": 1.0, "available_from": d + pd.Timedelta(days=1)})
            for s in ["VIXCLS", "T10Y2Y", "BAA10Y", "DGS10"]]
    cpi = pd.DataFrame({"series": "CPIAUCSL", "date": months, "value": np.arange(len(months)) + 100.0,
                        "available_from": months + pd.Timedelta(days=45)})
    un = cpi.assign(series="UNRATE")
    f = macro_features(pd.concat(base + [cpi, un]), d).set_index("date")
    # CPI for Jan 2020 is published ~15 Feb 2020: on 10 Feb the latest known month must be Dec 2019
    known = f.loc["2020-02-10", "cpi_yoy"]
    dec_2019 = (100 + 23) / (100 + 11) - 1
    assert known == pytest.approx(dec_2019)


def test_news_timing_4pm_rule():
    from src.features.news import assign_trading_date
    td = pd.bdate_range("2024-03-01", "2024-03-15")       # Fri 1 Mar ... (weekdays only)
    t = pd.Series(pd.to_datetime([
        "2024-03-01 15:59", "2024-03-01 16:00", "2024-03-02 11:00", "2024-03-04 08:00",
    ]).tz_localize("America/New_York").tz_convert("UTC"))
    got = assign_trading_date(t, td).dt.strftime("%Y-%m-%d").tolist()
    # before close Fri -> Fri; at 4pm Fri -> Mon; Saturday -> Mon; Mon pre-market -> Mon
    assert got == ["2024-03-01", "2024-03-04", "2024-03-04", "2024-03-04"]


def test_news_features_ignore_future_articles():
    from src.features.news import NEWS_FEATURES, news_features
    td = pd.bdate_range("2020-01-01", "2020-12-31")
    rng = np.random.default_rng(0)
    n = 3000
    arts = pd.DataFrame({"id": range(n), "tickers": rng.choice(["AAA", "BBB", "CCC"], n),
                         "created_utc": pd.to_datetime(rng.choice(td, n)) + pd.Timedelta(hours=15)})
    arts["created_utc"] = arts["created_utc"].dt.tz_localize("UTC")
    sc = pd.DataFrame({"id": range(n), "score": rng.uniform(-1, 1, n)})
    cut = pd.Timestamp("2020-08-31")
    a = news_features(arts, sc, td, ["AAA", "BBB", "CCC"], cross_sectional_rank=False).set_index(["date", "ticker"])
    sc2 = sc.copy()
    late = arts["created_utc"].dt.tz_convert(None) > cut + pd.Timedelta(days=1)
    sc2.loc[late.values, "score"] = 0.99                  # rewrite every future article
    b = news_features(arts, sc2, td, ["AAA", "BBB", "CCC"], cross_sectional_rank=False).set_index(["date", "ticker"])
    early = a.index.get_level_values("date") <= cut
    pd.testing.assert_frame_equal(a.loc[early, NEWS_FEATURES], b.loc[early, NEWS_FEATURES])


def test_gaps_never_stretch_targets():
    """A ticker with a 120-day hole must not get targets that jump across it."""
    from src.data.clean import align_to_calendar
    p = make_prices(n_stocks=3, start="2010-01-01", end="2012-12-31", signal="none")
    dates = sorted(p["date"].unique())
    hole = (p["ticker"] == "STK001") & p["date"].between(dates[200], dates[320])
    p = p[~hole]
    aligned = align_to_calendar(p)
    t = make_targets(aligned, horizons=(20,)).dropna(subset=["y_20"])
    cal = pd.DatetimeIndex(dates)
    pos = cal.get_indexer(t["date"]), cal.get_indexer(t["target_end_20"])
    assert (pos[1] - pos[0] == 20).all()                      # always exactly 20 trading days
    s = t[t["ticker"] == "STK001"]
    # last real price before the hole is dates[199]; up to 5 days are carried forward (to dates[204]),
    # so no target may start between dates[185] and the end of the hole
    assert not s["date"].between(dates[185], dates[320]).any()


def test_prob_up_and_conformal_basics():
    from scripts.run_brackets import QS, conformal_shift, prob_up
    row = np.array([[-0.10, -0.06, -0.02, 0.01, 0.04, 0.08, 0.12]])
    p = prob_up(row)[0]
    assert 0.5 < p < 0.75                                   # median above 0 -> more likely up than down
    assert prob_up(np.array([[0.01] * 7]))[0] > 0.95        # whole distribution above 0
    rng = np.random.default_rng(0)
    z = rng.normal(size=20000)
    too_narrow = np.tile(np.array([-2, -0.5, -0.3, 0, 0.3, 0.5, 2.0]), (len(z), 1))
    assert conformal_shift(too_narrow, z, 0.10, 0.90, 0.80) > 0.5   # widens a too-narrow 80% range


@pytest.mark.slow
def test_brackets_are_calibrated():
    from scripts.run_brackets import run as run_brackets
    r = run_brackets("synthetic", "volcluster", n_stocks=25, name="pytest_brackets", verbose=False)
    m = r["metrics"].set_index("method").loc["model"]
    assert abs(m["coverage_80"] - 0.80) < 0.04 and abs(m["coverage_50"] - 0.50) < 0.04


def test_fundamentals_quarters_ttm_and_timing():
    from tests.fake_fund import make
    from src.features.fundamentals import first_filed, fundamental_features, quarters, ttm
    f = make()
    ff = first_filed(f)
    fl = ff[(ff["item"] == "revenue") & ff["start"].notna()]
    q = quarters(fl).set_index("end")["q"]
    assert q[pd.Timestamp("2014-12-31")] == 130            # Q4 = full year - 9 months YTD
    t = ttm(fl, quarters(fl)).set_index("end")
    assert t.loc[pd.Timestamp("2016-03-31"), "ttm"] == 570
    dates = pd.bdate_range("2014-01-01", "2017-06-30")
    panel = pd.DataFrame({"date": dates, "ticker": "FAKE"})
    px = pd.DataFrame({"date": dates, "ticker": "FAKE", "close": 50.0, "split_factor": 1.0})
    r = fundamental_features(f, px, panel, cross_sectional_rank=False).set_index("date")
    assert np.isnan(r.loc["2015-02-20", "f_sales_yield"])   # filing day: not usable yet
    assert r.loc["2015-02-23", "f_sales_yield"] == pytest.approx(460 / 500)


def test_fundamentals_ignore_later_filings():
    from tests.fake_fund import make
    from src.features.fundamentals import FUND_FEATURES, fundamental_features
    f = make()
    cut = pd.Timestamp("2015-12-31")
    changed = f.copy()
    changed.loc[changed["filed"] > cut, "val"] *= 3          # rewrite everything filed later
    dates = pd.bdate_range("2014-01-01", "2017-06-30")
    panel = pd.DataFrame({"date": dates, "ticker": "FAKE"})
    px = pd.DataFrame({"date": dates, "ticker": "FAKE", "close": 50.0, "split_factor": 1.0})
    a = fundamental_features(f, px, panel, cross_sectional_rank=False).set_index("date")
    b = fundamental_features(changed, px, panel, cross_sectional_rank=False).set_index("date")
    pd.testing.assert_frame_equal(a.loc[:cut, FUND_FEATURES], b.loc[:cut, FUND_FEATURES])


def _sector_prices(n_per=6, seed=3):
    """Fake market: SPY + 4 sector ETFs; each stock follows one sector factor."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2012-01-01", "2016-12-31")
    mkt = rng.normal(0.0003, 0.01, len(d))
    fac = {e: rng.normal(0, 0.008, len(d)) for e in ["XLK", "XLE", "XLF", "XLV"]}
    rows = [("SPY", mkt)] + [(e, mkt + f) for e, f in fac.items()]
    truth = {}
    for e, f in fac.items():
        for k in range(n_per):
            t = f"{e[-1]}S{k}"
            truth[t] = e
            rows.append((t, mkt + 1.2 * f + rng.normal(0, 0.012, len(d))))
    px = pd.concat([pd.DataFrame({"date": d, "ticker": t, "adj_close": 50 * np.exp(np.cumsum(r))}) for t, r in rows])
    return px, truth


def test_sectors_recovered_from_prices():
    from src.features.sector import assign_sectors
    px, truth = _sector_prices()
    sec = assign_sectors(px, list(truth))
    last = sec[sec["date"] == sec["date"].max()].set_index("ticker")["sector"]
    assert (last.reindex(list(truth)) == pd.Series(truth)).mean() > 0.9
    first_use = sec["date"].min()
    assert first_use > px["date"].min() + pd.Timedelta(days=200)   # needs a year of history first


def test_filing_reaction_timing():
    from tests.fake_fund import make
    from src.features.fundamentals import filing_reaction
    f = make()
    dates = pd.bdate_range("2014-01-01", "2017-06-30")
    px = pd.concat([pd.DataFrame({"date": dates, "ticker": t, "adj_close": 100.0}) for t in ("SPY", "FAKE")])
    jump = (px["ticker"] == "FAKE") & (px["date"] >= "2015-04-27")      # +10% on the first day after filing
    px.loc[jump, "adj_close"] = 110.0
    r = filing_reaction(f, px).set_index("end")
    assert r.loc[pd.Timestamp("2015-04-27"), "react"] == pytest.approx(np.log(1.1))
    assert r.loc[pd.Timestamp("2015-04-27"), "avail"] >= pd.Timestamp("2015-04-29")


@pytest.mark.slow
def test_rank_objective_finds_signal():
    r = run("synthetic", "momentum", n_stocks=30, train_step=5, name="pytest_rank", verbose=False, objective="rank")
    xgb_ = r["metrics"].set_index("model").loc["xgboost"]
    assert xgb_["rank_ic"] > 0.03 and xgb_["ic_tstat_nw"] > 3


def test_kronos_features_use_only_past_forecasts(tmp_path, monkeypatch):
    import src.features.pretrained as P
    d = pd.bdate_range("2020-01-01", "2020-03-31")
    grid = d[::5]
    k = pd.DataFrame([(g, t, 0.0, v) for g in grid for t, v in (("SPY", 0.01), ("AAA", 0.03), ("BBB", -0.02))],
                     columns=["date", "ticker", "kronos_ret_5", "kronos_ret_20"])
    monkeypatch.setattr(P, "path", lambda key: tmp_path)
    k.to_parquet(tmp_path / "kronos_forecasts.parquet")
    panel = pd.DataFrame([(x, t) for x in d for t in ("AAA", "BBB")], columns=["date", "ticker"])
    m = P.kronos_features(panel, cross_sectional_rank=False).set_index(["date", "ticker"])
    assert m.loc[(grid[1], "AAA"), "kronos_xret_20"] == pytest.approx(0.02)      # 0.03 - SPY 0.01
    before_first = d[d < grid[0]]
    assert len(before_first) == 0 or m.loc[before_first, "kronos_xret_20"].isna().all()
    one_after = d[d.get_loc(grid[1]) + 1]
    assert m.loc[(one_after, "BBB"), "kronos_xret_20"] == pytest.approx(-0.03)   # carried from grid[1], not grid[2]
    assert (m.index.get_level_values("date") >= grid[0]).all() or m.loc[d[d < grid[0]], "kronos_xret_20"].isna().all()


def test_timesfm_features_use_only_past_forecasts(tmp_path, monkeypatch):
    """TimesFM forecasts: excess vs SPY, uncertainty = q90 - q10, and never used before the day they were made."""
    import src.features.pretrained as P
    d = pd.bdate_range("2020-01-01", "2020-03-31")
    grid = d[::5]
    rows = []
    for i, g in enumerate(grid):
        for t, v in (("SPY", 0.01), ("AAA", 0.03 + i), ("BBB", -0.02)):
            rows.append((g, t, 0.0, v, v - 0.05, v + 0.05))
    k = pd.DataFrame(rows, columns=["date", "ticker", "timesfm_ret_5", "timesfm_ret_20", "timesfm_q10_20", "timesfm_q90_20"])
    monkeypatch.setattr(P, "path", lambda key: tmp_path)
    k.to_parquet(tmp_path / "timesfm_forecasts.parquet")
    panel = pd.DataFrame([(x, t) for x in d for t in ("AAA", "BBB")], columns=["date", "ticker"])
    m = P.timesfm_features(panel, cross_sectional_rank=False).set_index(["date", "ticker"])
    assert m.loc[(grid[1], "AAA"), "timesfm_xret_20"] == pytest.approx(0.03 + 1 - 0.01)
    assert m.loc[(grid[1], "AAA"), "timesfm_unc_20"] == pytest.approx(0.10)
    day_before = d[d.get_loc(grid[2]) - 1]          # must still use grid[1]'s forecast, not grid[2]'s
    assert m.loc[(day_before, "AAA"), "timesfm_raw_20"] == pytest.approx(0.03 + 1 - 0.01)


def test_timesfm_runner_ignores_future_prices(tmp_path, monkeypatch):
    """Scramble prices after a date: forecasts made on or before that date must not change (mock model, no GPU)."""
    import src.models.timesfm_runner as R
    px = make_prices(n_stocks=5, start="2012-01-01", end="2014-12-31", signal="none")
    uni = pd.DataFrame({"ticker": [t for t in px["ticker"].unique() if t != "SPY"], "type": "stock",
                        "start": pd.NaT, "end": pd.NaT})
    monkeypatch.setattr(R, "load_universe", lambda: uni)
    monkeypatch.setattr(R, "path", lambda key: tmp_path)

    def forecasts(prices):
        prices.to_parquet(tmp_path / "prices.parquet")
        (tmp_path / "timesfm_forecasts.parquet").unlink(missing_ok=True)
        R.run(years=(2013, 2014), mock=True, step=20)
        return pd.read_parquet(tmp_path / "timesfm_forecasts.parquet").set_index(["date", "ticker"]).sort_index()

    a = forecasts(px.copy())
    cut = pd.Timestamp("2013-12-31")
    b_px = px.copy()
    late = b_px["date"] > cut
    for c in ("open", "high", "low", "close", "adj_close"):
        b_px.loc[late, c] *= np.random.default_rng(3).uniform(0.7, 1.3, late.sum())
    b = forecasts(b_px)
    early = a.index.get_level_values("date") <= cut
    assert early.sum() > 50
    pd.testing.assert_frame_equal(a[early], b.loc[a.index[early]])
    assert not np.allclose(a[~early].values, b.loc[a.index[~early]].values)   # later ones did change
    assert set(R.COLS) <= set(a.columns) and (a["timesfm_q90_20"] > a["timesfm_q10_20"]).all()


def test_ensemble_rank_is_scale_free():
    from src.models.ensemble import ensemble_rank
    d = np.array(["a"] * 4 + ["b"] * 4)
    p1 = np.array([1, 2, 3, 4, 10, 20, 30, 40.0])
    p2 = p1 * 1000 - 7                                   # same order, different scale -> same ranks
    e = ensemble_rank([p1, p2], d)
    assert np.allclose(e, ensemble_rank([p1], d))
    assert np.allclose(pd.Series(e).groupby(d).mean().values, 0.0)
    assert np.allclose(ensemble_rank([p1, -p1], d, weights=[1, 0]), ensemble_rank([p1], d))   # weight 0 = ignored
    assert np.allclose(ensemble_rank([p1, -p1], d, weights=[0, 0]), 0.0)                      # all 0 -> equal


@pytest.mark.slow
def test_ensemble_finds_signal_and_not_noise():
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    models = ("random_walk", "xgboost", "lightgbm", "mlp", "ridge", "ensemble")
    good = run("synthetic", "momentum", models=models, n_stocks=30, train_step=5, name="pytest_ens_m", verbose=False)
    t = good["metrics"].set_index("model")
    for m in models[1:]:
        assert t.loc[m, "rank_ic"] > 0.03 and t.loc[m, "ic_tstat_nw"] > 3, m
    noise = run("synthetic", "none", models=models, n_stocks=30, train_step=5, name="pytest_ens_n", verbose=False)
    t = noise["metrics"].set_index("model")
    for m in models[1:]:
        assert t.loc[m, "ic_tstat_nw"] < 2.5, m          # no 'skill' on pure noise


def test_v11_options_find_signal_not_noise_and_use_only_the_past():
    """v1.1 candidates (ranking-aware loss, 3-5 year trend inputs, risk-adjusted target): each still finds a planted
    signal and shows no skill on noise; ranking-loss batches hold whole dates; long-term inputs use past prices only."""
    pytest.importorskip("torch")
    from src.models.ensemble import MLPForecaster
    d = np.repeat(np.arange(50), 37)                                   # 50 dates x 37 stocks
    batches = MLPForecaster._date_batches(d, 200, np.random.default_rng(0))
    assert sorted(np.concatenate([np.concatenate(b) for b in batches]).tolist()) == list(range(len(d)))
    for b in batches:
        for grp in b:
            assert len(np.unique(d[grp])) == 1 and len(grp) == 37          # every group = one complete date
    for kw in ({"loss": "rankmix"}, {"use_long": True}, {"target": "riskadj"}):
        good = run("synthetic", "momentum", models=("random_walk", "mlp"), n_stocks=30, train_step=5,
                   name="pytest_v11_m", verbose=False, **kw)
        t = good["metrics"].set_index("model")
        assert t.loc["mlp", "rank_ic"] > 0.03 and t.loc["mlp", "ic_tstat_nw"] > 3, kw
        noise = run("synthetic", "none", models=("random_walk", "mlp"), n_stocks=30, train_step=5,
                    name="pytest_v11_n", verbose=False, **kw)
        assert noise["metrics"].set_index("model").loc["mlp", "ic_tstat_nw"] < 2.5, kw
    # long-term inputs on date t do not change when prices after t change
    from scripts.run_experiment import build_panel, load_prices
    from src.config import load_settings
    s = load_settings()
    px = load_prices("synthetic", "none", 12, s["benchmark"], False)
    cut = px["date"].sort_values().unique()[-300]
    a, _ = build_panel(px, s, "synthetic", False, use_long=True)
    later = px.copy()
    later.loc[later["date"] > cut, "adj_close"] *= np.random.default_rng(1).uniform(0.5, 2.0, (later["date"] > cut).sum())
    b, _ = build_panel(later, s, "synthetic", False, use_long=True)
    ka = a[a["date"] <= cut].set_index(["date", "ticker"])[["lt_ret_3y", "lt_ret_5y"]].sort_index()
    kb = b[b["date"] <= cut].set_index(["date", "ticker"])[["lt_ret_3y", "lt_ret_5y"]].sort_index()
    assert ka.notna().sum().min() > 0 and np.allclose(ka.fillna(9).values, kb.fillna(9).values)


def test_insider_trades_parse_match_and_count_only_after_filing():
    """SEC Form 4 data set -> purchases/sales; matched to our tickers by company number or, failing that, by the
    filed ticker only while it was an index member; a trade counts from the day after its FILING, not its trade date."""
    import io, zipfile
    from src.ingest.insiders import parse_zip
    from src.features.insiders import insider_features, match, ticker_cik
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("SUBMISSION.tsv", "ACCESSION_NUMBER\tFILING_DATE\tISSUERCIK\tISSUERTRADINGSYMBOL\tDOCUMENT_TYPE\n"
                   "a1\t05-MAR-2020\t111\tAAA\t4\na2\t10-MAR-2020\t222\tbbb.b\t4\na3\t12-MAR-2020\t111\tAAA\t3\n"
                   "a4\t20-MAR-2020\t333\tOLD\t4\n")
        z.writestr("REPORTINGOWNER.tsv", "ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNER_RELATIONSHIP\n"
                   "a1\t9\tDirector,Officer\na2\t8\tTenPercentOwner\na3\t9\tOfficer\na4\t7\tDirector\n")
        z.writestr("NONDERIV_TRANS.tsv", "ACCESSION_NUMBER\tTRANS_DATE\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\tTRANS_ACQUIRED_DISP_CD\n"
                   "a1\t02-MAR-2020\tP\t100\t10\tA\na1\t02-MAR-2020\tM\t50\t0\tA\na2\t09-MAR-2020\tS\t10\t5\tD\n"
                   "a3\t11-MAR-2020\tP\t1\t1\tA\na4\t19-MAR-2020\tP\t5\t2\tA\n")
    tr = parse_zip(buf.getvalue())
    assert list(tr["accession"]) == ["a1", "a2", "a4"]             # option exercise (M) and Form 3 left out
    assert tr.loc[0, "value"] == 1000 and tr.loc[0, "insider"] and not tr.loc[1, "insider"] and tr.loc[1, "symbol"] == "BBB-B"
    cmap = ticker_cik(pd.DataFrame({"ticker": ["AAA", "BBB-B"], "cik": [111, 222]}))
    spells = pd.DataFrame({"ticker": ["OLD"], "start": [pd.Timestamp("2010-01-01")], "end": [pd.Timestamp("2015-01-01")]})
    m = match(tr, cmap, spells)
    assert set(m["ticker"]) == {"AAA", "BBB-B"}                     # 'OLD' was filed after it left the index: not ours
    idx = pd.DataFrame({"date": pd.to_datetime(["2020-03-05", "2020-03-06", "2020-06-10", "2020-03-06"]),
                        "ticker": ["AAA", "AAA", "AAA", "BBB-B"]})
    f = insider_features(m, idx, rank=False)
    assert f.loc[0, "ins_buyers_90"] == 0                          # filed 5 Mar: not usable on 5 Mar
    assert f.loc[1, "ins_buyers_90"] == 1 and np.isclose(f.loc[1, "ins_buy_30"], np.log1p(1000)) and f.loc[1, "ins_net_90"] == 1
    assert f.loc[2, "ins_buyers_90"] == 0 and f.loc[2, "ins_buy_30"] == 0   # more than 90 days later: gone
    assert f.loc[3, "ins_buyers_90"] == 0 and f.loc[3, "ins_sell_90"] == 0  # a 10% holder is not an insider here


def test_live_record_scores_only_finished_windows(tmp_path, monkeypatch):
    """The live record scores each logged forecast once its window has ended, against SPY; unfinished windows
    are left out and dated; a split after a range was logged does not count as a miss."""
    from src.models import live_record as lr
    monkeypatch.setattr(lr, "RANKS", tmp_path / "f"); monkeypatch.setattr(lr, "RANGES", tmp_path / "r")
    days = pd.bdate_range("2026-11-02", periods=12)
    tick = [f"S{i:02d}" for i in range(25)]
    rows = []
    for d_i, d in enumerate(days):
        rows.append({"ticker": "SPY", "date": d, "close": 100.0, "adj_close": 100.0})
        for k, tk in enumerate(tick):
            g = 1 + 0.001 * (k - 12) * d_i                           # higher k = did better than the market
            # today's file is split-adjusted: S24 traded at 100 x g before a 2-for-1 split on day 8, the file says 50 x g
            rows.append({"ticker": tk, "date": d, "close": 50 * g, "adj_close": 50 * g})
    px = pd.DataFrame(rows)
    (tmp_path / "f").mkdir()
    for d in days[:2]:
        pd.DataFrame({"asof": f"{d:%Y-%m-%d}", "ticker": tick, "horizon": 5, "score": range(25),
                      "pct": [(i + 1) / 25 for i in range(25)]}).to_csv(tmp_path / "f" / f"{d:%Y-%m-%d}.csv", index=False)
    pd.DataFrame({"asof": f"{days[-1]:%Y-%m-%d}", "ticker": tick, "horizon": 5, "score": range(25),
                  "pct": [(i + 1) / 25 for i in range(25)]}).to_csv(tmp_path / "f" / f"{days[-1]:%Y-%m-%d}.csv", index=False)
    lr.log_ranges(days[2], [{"ticker": "S24", "horizon": 5, "close": 100.0 * (1 + 0.012 * 2),   # in pre-split dollars
                             "lo50": 1, "hi50": 2, "lo80": 95.0, "hi80": 115.0, "lo90": 90.0, "hi90": 120.0}])
    out = lr.score(px)
    r = out["ranking"]["5"]
    assert r["days"] == 2 and r["forecasts"] == 50 and r["rank_ic"] > 0.99          # the last day's window has not ended
    assert r["top20_beat"] == 1.0 and r["bottom20_beat"] == 0.0
    assert out["since"] == f"{days[0]:%Y-%m-%d}" and out["next"]["5"] > f"{days[-1]:%Y-%m-%d}"
    assert out["ranges"]["5"]["held"]["80"] == 1.0 and out["ranges"]["5"]["held"]["50"] == 0.0   # split undone


def test_yahoo_rebuilds_raw_prices_around_splits():
    """Yahoo 'Close' is split-adjusted; we must rebuild the raw traded price like Tiingo's 'close'."""
    from src.ingest.yahoo import to_tiingo_format
    idx = pd.bdate_range("2020-01-01", periods=6)
    raw_close = np.array([100, 102, 51, 52, 26, 27.0])            # 2:1 split on day 3, 2:1 again on day 5
    splits = np.array([0, 0, 2, 0, 2, 0.0])
    later = np.array([4, 4, 2, 2, 1, 1.0])                         # splits after each day
    y = pd.DataFrame({"Open": raw_close / later, "High": raw_close / later, "Low": raw_close / later,
                      "Close": raw_close / later, "Adj Close": raw_close / later * 0.99,
                      "Volume": 1000 * later, "Dividends": 0.0, "Stock Splits": splits}, index=idx)
    out = to_tiingo_format(y, "TEST")
    assert np.allclose(out["close"], raw_close)
    assert np.allclose(out["volume"], 1000)                        # raw shares traded
    assert list(out["splitFactor"]) == [1, 1, 2, 1, 2, 1]
    assert set(out.columns) >= {"date", "open", "high", "low", "close", "volume", "adjClose", "adjVolume",
                                "divCash", "splitFactor", "ticker", "source"}


def test_yahoo_prune_sets_aside_recycled_symbols(tmp_path):
    """'S' = Sprint in the index from 2000, but Yahoo's 'S' history starts 2021 (SentinelOne) -> rejected."""
    from src.ingest.yahoo import prune
    def f(t, start, src, n=50):
        pd.DataFrame({"date": pd.bdate_range(start, periods=n).strftime("%Y-%m-%dT00:00:00.000Z"),
                      "adjClose": 1.0, "source": src}).to_parquet(tmp_path / f"{t}.parquet")
    f("S", "2021-06-30", "yahoo")         # recycled
    f("PEP", "2000-01-03", "yahoo")       # fine
    f("V", "2008-03-19", "yahoo")         # IPO 2008, joined index 2009 -> fine
    f("OLD", "2015-01-02", "tiingo")      # Tiingo files are never touched
    f("SPGI", "2001-01-02", "yahoo")      # history starts 1 year after our data window -> fine
    f("FOXA", "2019-03-12", "yahoo")      # current member, new company from 2019 -> kept (today's symbol)
    f("SNDK", "2025-02-13", "yahoo")      # old spell 2006-16 can't match, new spell from 2025 does -> kept
    f("KVUE", "2026-10-30", "yahoo", n=1)  # delisted: Yahoo keeps one stub row -> set aside even though "current"
    u = pd.DataFrame({"ticker": ["S", "PEP", "V", "OLD", "SPGI", "FOXA", "SNDK", "SNDK", "KVUE"],
                      "start": pd.to_datetime(["2000-01-01", "2000-01-01", "2009-12-21", "2000-01-01", "2000-01-01",
                                               "2004-12-20", "2006-04-20", "2025-11-28", "2023-08-25"]),
                      "end": pd.to_datetime(["2013-07-09", None, None, None, None, None, "2016-05-12", None, None])})
    moved = prune(tmp_path, u)
    assert [m.split()[0] for m in moved] == ["KVUE", "S"]
    assert (tmp_path / "_rejected" / "KVUE.parquet").exists()
    assert (tmp_path / "_rejected" / "S.parquet").exists() and (tmp_path / "PEP.parquet").exists()
    assert (tmp_path / "OLD.parquet").exists() and (tmp_path / "SPGI.parquet").exists()
    assert (tmp_path / "FOXA.parquet").exists() and (tmp_path / "SNDK.parquet").exists()
    assert [m.split()[0] for m in prune(tmp_path, u)] == ["KVUE", "S"]   # re-running is stable (restores, re-checks)


@pytest.mark.slow
def test_crash_risk_is_calibrated_and_beats_baserate():
    from scripts.run_crash_risk import run as crash_run
    r = crash_run("synthetic", "volcluster", n_stocks=30, name="pytest_crash", verbose=False)
    t = r["metrics"].set_index("method")
    assert t.loc["model", "auc"] > 0.55 and t.loc["model", "brier_skill"] > 0     # finds the volatility signal
    c = r["calibration"]
    assert (c["actual"] - c["predicted"]).abs().max() < 0.08                        # "20%" means about 20%


def test_sector_neutral_target_is_stock_minus_its_sector_etf():
    from scripts.run_experiment import build_panel
    from src.config import load_settings
    px = make_prices(n_stocks=12, start="2010-01-01", end="2013-12-31", signal="none")
    w = px.pivot(index="date", columns="ticker", values="adj_close")
    stocks = [c for c in w if c != "SPY"]
    etfs = []
    for name, members in (("XLK", stocks[:4]), ("XLE", stocks[4:8]), ("XLF", stocks[8:])):
        e = w[members].pct_change().mean(axis=1).fillna(0).add(1).cumprod().mul(100).rename(name)
        etfs.append(pd.DataFrame({"date": e.index, "ticker": name, "adj_close": e.values}))
    e = pd.concat(etfs)
    for c in ("open", "high", "low", "close"):
        e[c] = e["adj_close"]
    e["volume"] = 1e6
    s = load_settings()
    panel, _ = build_panel(pd.concat([px, e[px.columns]], ignore_index=True), s, "synthetic", False, use_sectors=True)
    p = panel[panel["sector_etf"].notna() & panel["ys_20"].notna()].sample(50, random_state=0)
    ey = panel.set_index(["date", "ticker"])["y_20"]
    for _, r in p.iterrows():
        assert r["ys_20"] == pytest.approx(r["y_20"] - ey[(r["date"], r["sector_etf"])])
    assert panel.loc[panel["ticker"].isin(stocks[:4]), "sector_etf"].dropna().eq("XLK").mean() > 0.8


def test_recovery_events_measure_days_back_to_pre_drop_price():
    """Flat at 100, falls to 85 in 5 days, climbs back to 100 thirty days after the low."""
    from scripts.run_recovery import find_events, recovered_within
    d = pd.bdate_range("2015-01-01", periods=400)
    p = np.full(400, 100.0)
    p[200:205] = [97, 94, 91, 88, 85]
    p[205:235] = np.linspace(85.5, 100.0, 30)             # back at 100 on index 234
    px = pd.concat([pd.DataFrame({"date": d, "ticker": "AAA", "adj_close": p}),
                    pd.DataFrame({"date": d, "ticker": "SPY", "adj_close": 100.0})])
    ev = find_events(px, "SPY", drop=0.10, window=5)
    assert len(ev) == 1
    e = ev.iloc[0]
    assert e["date"] == d[203] and e["ev_drop"] == pytest.approx(0.88 - 1) and e["ev_market"] == 0
    assert e["days"] == 234 - 203                          # first close back at the pre-drop price (100)
    assert recovered_within(ev, 20, 10 ** 6).iloc[0] == 0 and recovered_within(ev, 60, 10 ** 6).iloc[0] == 1
    assert np.isnan(recovered_within(ev, 60, 203 + 30).iloc[0])     # window reaches the holdout -> unknown


@pytest.mark.slow
def test_recovery_model_has_no_skill_on_random_prices():
    from scripts.run_recovery import run as rec_run
    r = rec_run("synthetic", "volcluster", n_stocks=60, name="pytest_recovery", verbose=False)
    c = r["curve"].set_index("segment").loc["all crashes"]
    shares = [c[f"recovered_{h}d"] for h in (5, 10, 20, 60, 120, 250)]
    assert all(a <= b for a, b in zip(shares, shares[1:]))            # more time -> more recoveries
    assert 0.42 < r["metrics"].set_index("method").loc["model", "auc"] < 0.58   # random walk: nothing to learn


def test_sec_events_parse_8k_items():
    from src.ingest.sec_events import describe, parse_block
    block = {"form": ["8-K", "10-Q", "8-K", "4", "8-K/A"],
             "filingDate": ["2024-01-25", "2024-02-01", "2024-03-05", "2024-03-06", "2024-03-07"],
             "acceptanceDateTime": ["2024-01-25T21:05:11.000Z", "2024-02-01T12:00:00.000Z",
                                    "2024-03-05T13:30:00.000Z", "2024-03-06T10:00:00.000Z", "2024-03-07T22:00:00.000Z"],
             "items": ["2.02,9.01", "", "4.02,5.02", "", "8.01"],
             "accessionNumber": ["a1", "a2", "a3", "a4", "a5"]}
    df = parse_block(block, "TEST", 123)
    assert list(df["accession"]) == ["a1", "a3", "a5"]                     # only 8-K / 8-K/A kept
    assert df.loc[0, "ev_earnings"] and not df.loc[0, "ev_restatement"] and df.loc[0, "severity"] == 1
    assert df.loc[1, "ev_restatement"] and df.loc[1, "ev_management_change"] and df.loc[1, "severity"] == 3
    assert df.loc[2, "severity"] == 0 and str(df["accepted"].dt.tz) == "UTC"
    assert describe("4.02,5.02").startswith("earlier financial reports")   # most serious first
    assert describe("9.01") == "routine filing"


def test_universe_renames_and_recycled_symbols():
    """FB -> META becomes one continuous spell; a symbol whose prices start years late and run on after the
    stock left the index is rejected; a current member with a late price start is kept."""
    import scripts.build_universe as B
    hist = pd.DataFrame({"date": pd.to_datetime(["2014-01-02", "2022-06-08", "2022-06-09", "2024-01-02"]),
                         "tickers": ["FB,EP,IR,AAA", "FB,IR,AAA", "META,IR,AAA,TT", "META,IR,AAA,TT,FOXA"]})
    iv = B.to_intervals(B.apply_renames(hist), "2000-01-01")
    meta = iv[iv["source_ticker"] == "META"]
    assert len(meta) == 1 and pd.isna(meta["end"].iloc[0]) and meta["start"].iloc[0] == pd.Timestamp("2014-01-02")
    assert "FB" not in set(iv["source_ticker"])
    assert set(iv["source_ticker"]) >= {"TT", "IR"}                 # IR before Mar 2020 counted as TT
    assert iv[iv["source_ticker"] == "TT"]["start"].min() == pd.Timestamp("2014-01-02")
    tiingo = pd.DataFrame({"ticker": ["META", "EP", "AAA", "FOXA"],
                           "startDate": pd.to_datetime(["2012-05-18", "2018-02-01", "2000-01-03", "2023-06-01"]),
                           "endDate": pd.to_datetime(["2026-11-05"] * 4)})
    hist2 = pd.DataFrame({"date": pd.to_datetime(["2014-01-02", "2019-06-03", "2024-01-02"]),
                          "tickers": ["FB,EP,AAA,FOXA", "FB,AAA,FOXA", "META,AAA,FOXA"]})
    st = B.match(B.to_intervals(B.apply_renames(hist2), "2000-01-01"), tiingo).set_index("ticker")["status"]
    assert st["META"] == "covered" and st["AAA"] == "covered"
    assert st["EP"].startswith("symbol reused")        # left in 2019; its symbol's prices start 2018 and run to 2026
    assert st["FOXA"] == "covered (partial history)"   # current member whose prices start late: kept


def test_sec_matches_guard_against_reused_symbols_and_wrong_predecessors():
    """A symbol whose SEC registrant keeps filing years after the stock's prices ended belongs to another
    company today; and a predecessor number is only used if the SEC name matches."""
    from src.ingest.edgar import predecessor_ok, reused_sec_tickers
    filed = pd.Series(pd.to_datetime(["2026-10-30", "2026-11-01", "2014-11-05", "2026-08-01"]),
                      index=["CPWR", "AAPL", "OLDCO", "NOPX"])
    price = pd.Series(pd.to_datetime(["2014-12-15", "2026-11-11", "2014-12-01"]), index=["CPWR", "AAPL", "OLDCO"])
    assert reused_sec_tickers(filed, price) == ["CPWR"]          # no prices (NOPX) -> left alone
    price["CPWR"] = pd.Timestamp("2026-11-05")                    # price file continues under the reused symbol
    assert reused_sec_tickers(filed, price) == ["CPWR"]          # still left out: listed in SEC_WRONG_COMPANY
    assert predecessor_ok(1001039, "TWDC Enterprises 18 Corp.") and predecessor_ok(1001039, "WALT DISNEY CO/")
    assert predecessor_ok(1135152, "FMC TECHNOLOGIES INC") and not predecessor_ok(1135152, "Some Other Corp")
    assert predecessor_ok(999, "anything")                        # no expectation recorded -> allowed


def test_universe_audit_counts_members_with_prices():
    """Survivorship check: a member with no prices lowers the yearly coverage; a spell whose price file starts
    after the spell ended (later company under the same symbol) has zero coverage."""
    from scripts.audit_universe import coverage_by_year, relative_volume, spell_coverage
    days = pd.bdate_range("2001-01-02", "2003-12-31")
    px = pd.concat([pd.DataFrame({"ticker": "AAA", "date": days}),
                    pd.DataFrame({"ticker": "OLD", "date": pd.bdate_range("2003-07-01", "2003-12-31")})])
    u = pd.DataFrame({"ticker": ["AAA", "OLD"], "start": pd.to_datetime(["2000-01-01", "2000-01-01"]),
                      "end": pd.to_datetime([None, "2002-12-31"])})
    rep = pd.concat([u, pd.DataFrame({"ticker": ["GONE"], "start": pd.to_datetime(["2000-01-01"]),
                                      "end": pd.to_datetime([None])})])
    sc = spell_coverage(u, px).set_index("ticker")["coverage"]
    assert sc["AAA"] > 0.7 and sc["OLD"] == 0
    cy = coverage_by_year(rep, u, px).set_index("year")
    assert cy.loc[2002, "index_members"] == 3 and cy.loc[2002, "with_prices"] == 1    # OLD has no prices yet, GONE never
    assert cy.loc[2003, "index_members"] == 2 and cy.loc[2003, "with_prices"] == 1
    # an impostor history trades a tiny fraction of what real members trade
    pv = pd.concat([pd.DataFrame({"ticker": t, "date": days, "close": 50.0, "volume": v})
                    for t, v in [("AAA", 2e6), ("BBB", 3e6), ("CCC", 1e6), ("TINY", 1e3)]])
    uv = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC", "TINY"], "start": pd.to_datetime(["2000-01-01"] * 4),
                       "end": pd.to_datetime([None] * 4)})
    rv = relative_volume(uv, pv).set_index("ticker")["rel_volume"]
    assert rv["TINY"] < 0.05 and rv[["AAA", "BBB", "CCC"]].min() > 0.3


def _range_world(n_stocks=40, days=1500, seed=3, earn_boost=2.2):
    """Random-walk stocks with their own volatility; every 65th trading day (13 weeks, so the same date
    each year) is an 'earnings day' with a bigger move."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=days)
    rows, ev = [], []
    for k in range(n_stocks):
        vol = rng.uniform(0.008, 0.03)
        r = rng.normal(0, vol, days)
        earn = np.arange(40 + k % 20, days, 65)
        r[earn] *= earn_boost * 2
        c = 50 * np.exp(np.cumsum(r))
        o = np.r_[50, c[:-1]] * np.exp(rng.normal(0, vol / 4, days))
        rows.append(pd.DataFrame({"ticker": f"S{k:02d}", "date": dates, "open": o, "close": c, "adj_close": c,
                                  "high": np.maximum(o, c) * np.exp(np.abs(rng.normal(0, vol / 3, days))),
                                  "low": np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, vol / 3, days)))}))
        ev.append(pd.DataFrame({"ticker": f"S{k:02d}", "filed": dates[earn], "ev_earnings": True}))
    px = pd.concat(rows, ignore_index=True)
    u = pd.DataFrame({"ticker": px["ticker"].unique(), "start": pd.Timestamp("2000-01-01"), "end": pd.NaT})
    return px, u, pd.concat(ev, ignore_index=True)


def test_vol_ranges_use_only_the_past_and_hold_as_often_as_they_say():
    from src.models import vol_ranges as vr
    px, u, ev = _range_world()
    spy = px[px["ticker"] == "S00"].assign(ticker="SPY")              # a stand-in market for the mood input
    f = vr.features(px, spy)
    # no look-ahead: changing prices after a date must not change anything known on that date
    cut = px["date"] <= "2012-06-29"
    px2 = px.copy()
    px2.loc[~cut, ["open", "high", "low", "close", "adj_close"]] *= 3.0
    f2 = vr.features(px2, spy.assign(**{c: np.where(spy["date"] <= "2012-06-29", spy[c], spy[c] * 3) for c in ["open", "high", "low", "close", "adj_close"]}))
    for c in vr.MEASURES + ["vol", "m_short", "m_long"]:
        assert np.allclose(f2.loc[cut.values, c].dropna(), f.loc[cut.values, c].dropna()), c
    assert np.allclose(vr.daily_vol(px)[cut].dropna(), f.loc[cut.values, "vol"].dropna())
    et = vr.earnings_typical(px, ev)
    assert (et["e_typ"] > 0).all() and len(et) > 0
    # walk-forward hit rates land near what the range claims
    est = vr.expected_earnings(ev)
    m = vr.panel(f, u, est, 5, et)
    tr = vr.track_record(m, 5, first_year=2013, last_year=2015)
    for lv in ("50", "80", "90"):
        assert abs(tr["levels"][lv]["hit_rate"] - int(lv) / 100) < 0.04, (lv, tr["levels"][lv])
    # earnings windows get a wider range, and it still holds there
    e80 = tr["levels"]["80"]
    assert e80["avg_width_earnings"] > 1.1 * e80["avg_width_other"]
    assert e80["hit_rate_earnings"] > 0.72
    # the target day's high and low bounds hold about 9 times in 10
    assert abs(tr["day"]["high_held"] - 0.9) < 0.04 and abs(tr["day"]["low_held"] - 0.9) < 0.04, tr["day"]
    # today's ranges nest: 50% inside 80% inside 90%, around the price; the day's bounds sit outside the 50% range
    fitted = vr.fit(m, 5)
    row = {**f.iloc[-1][vr.MEASURES + ["vol", "m_short", "m_long"]].to_dict(), "e_typ": np.nan, "earn": False}
    r = vr.ranges_today(100.0, row, 5, fitted)
    b = r["bands"]
    assert b["90"][0] < b["80"][0] < b["50"][0] < 100 < b["50"][1] < b["80"][1] < b["90"][1]
    assert r["day"]["lo"] < b["50"][0] and r["day"]["hi"] > b["50"][1] and b["50"][0] < r["day"]["mid"] < b["50"][1]
    assert vr.ranges_today(100.0, {**row, "earn": True}, 5, fitted)["bands"]["80"][1] > b["80"][1]


def test_vol_ranges_are_uneven_when_prices_drift():
    """Up and down are fitted separately: with an upward drift the range and its middle sit above today's price."""
    from src.models import vol_ranges as vr
    px, u, ev = _range_world()
    days = px.groupby("ticker").cumcount().to_numpy()
    lift = np.exp(0.0015 * days)                                      # about +0.75% a week
    for c in ["open", "high", "low", "close", "adj_close"]:
        px[c] = px[c] * lift
    f = vr.features(px)                                               # no market file: mood counts as neutral
    m = vr.panel(f, u, vr.expected_earnings(ev), 5, vr.earnings_typical(px, ev))
    fitted = vr.fit(m, 5)
    row = {**f.iloc[-1][vr.MEASURES + ["vol", "m_short", "m_long"]].to_dict(), "e_typ": np.nan, "earn": False}
    r = vr.ranges_today(100.0, row, 5, fitted)
    assert r["day"]["mid"] > 100.3
    assert r["bands"]["80"][1] - 100 > 100 - r["bands"]["80"][0]


def test_expected_earnings_window_flag():
    from src.models import vol_ranges as vr
    ev = pd.DataFrame({"ticker": ["AAA", "AAA", "BBB"], "filed": pd.to_datetime(["2023-02-01", "2023-05-03", "2023-03-15"]),
                       "ev_earnings": [True, True, False]})
    est = vr.expected_earnings(ev)
    assert list(est) == ["AAA"]                                     # BBB's filing was not an earnings report
    nxt = vr.next_expected("AAA", "2024-01-20", est)
    assert nxt == pd.Timestamp("2024-01-31")                        # last year's 1 Feb, same weekday a year later
    flags = vr.earnings_in_window(["AAA", "AAA", "BBB"], pd.to_datetime(["2024-01-22", "2024-02-12", "2024-01-22"]),
                                  pd.to_datetime(["2024-01-29", "2024-02-19", "2024-01-29"]), est)
    assert flags.tolist() == [True, False, False]                   # within 3 days of the window end; too early; no calendar


def test_last_close_day_waits_for_the_market_to_close():
    """The daily update must never treat an unfinished trading day as a closing price."""
    from src.ingest import live
    ny = lambda s: pd.Timestamp(s, tz="America/New_York")
    assert live.last_close_day(ny("2026-11-16 10:00")) == pd.Timestamp("2026-11-13")   # Monday morning -> Friday
    assert live.last_close_day(ny("2026-11-16 16:05")) == pd.Timestamp("2026-11-13")   # closed, prices not final yet
    assert live.last_close_day(ny("2026-11-16 16:30")) == pd.Timestamp("2026-11-16")   # Monday evening -> Monday
    assert live.last_close_day(ny("2026-11-15 12:00")) == pd.Timestamp("2026-11-13")   # Sunday -> Friday
    # the same moment given in another time zone gives the same answer (Karachi is 10 hours ahead in November)
    assert live.last_close_day(pd.Timestamp("2026-11-17 03:00", tz="Asia/Karachi")) == pd.Timestamp("2026-11-16")


def test_live_update_keeps_finished_days_only_and_survives_missing_tickers(tmp_path, monkeypatch):
    from src.ingest import live
    last = live.last_close_day()
    days = pd.bdate_range(end=last + pd.to_timedelta(1, unit="D"), periods=30)   # includes a day after the last close
    days = days[days <= last + pd.to_timedelta(1, unit="D")]

    def fake(ticker, start):
        if ticker == "GONE":
            return pd.DataFrame()
        if ticker == "BOOM":
            raise ConnectionError("Yahoo did not answer")
        n = len(days)
        h = pd.DataFrame({"Open": np.linspace(100, 110, n), "High": np.linspace(101, 111, n), "Low": np.linspace(99, 109, n),
                          "Close": np.linspace(100.5, 110.5, n), "Adj Close": np.linspace(98, 110.5, n),
                          "Volume": np.full(n, 1e6)}, index=days.tz_localize("America/New_York"))
        h.iloc[3, h.columns.get_loc("Close")] = np.nan                              # a hole Yahoo sometimes leaves
        return h

    px, failed = live.download(["AAA", "BBB", "GONE", "BOOM"], last, fetch=fake, pause=0.001)
    assert sorted(failed) == ["BOOM", "GONE"]
    assert list(px.columns) == live.COLS and set(px["ticker"]) == {"AAA", "BBB"}
    assert px["date"].max() <= last                                    # the unfinished day was dropped
    assert px["close"].notna().all() and len(px[px["ticker"] == "AAA"]) == (days <= last).sum() - 1

    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(live, "FILE", tmp_path / "prices.parquet")
    monkeypatch.setattr(live, "wanted_all", lambda: ["AAA", "BBB", "CCC"])
    no_alpaca = lambda tickers, day: {}                                # tests never call Alpaca
    assert live.update(fetch=fake, bars=no_alpaca) is True
    assert live.status()["tickers"] == 3 and live.status()["day"] == px["date"].max()
    assert live.update(fetch=fake, bars=no_alpaca) is False            # already current: nothing downloaded again
    # if most tickers fail (no internet), the file on disk is kept as it is
    monkeypatch.setattr(live, "wanted_all", lambda: ["BOOM", "GONE", "AAA"])
    before = (tmp_path / "prices.parquet").stat().st_mtime_ns
    assert live.update(force=True, fetch=fake, bars=no_alpaca) is False
    assert (tmp_path / "prices.parquet").stat().st_mtime_ns == before


def test_unfinished_last_day_from_yahoo_is_corrected_or_left_out(tmp_path, monkeypatch):
    """18 Nov 2026: Yahoo gave the server a late-morning bar as the finished day (closes off by up to 2%, a quarter
    of the volume). The newest day is checked against Alpaca's consolidated bars and corrected; without Alpaca it
    is left out when its volume shows it was not finished. A file saved before the check is fixed on the next start."""
    from src.ingest import live
    days = pd.bdate_range("2026-10-20", "2026-11-18")
    rows = []
    for t in [f"S{i:02d}" for i in range(12)]:
        for d in days:
            rows.append({"ticker": t, "date": d, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                         "volume": 3e7 if d == days[-1] else 1e8, "adj_close": 100.0})   # last day: mid-morning bar
    px = pd.DataFrame(rows)[live.COLS]
    real = lambda tickers, day: {t: {"open": 100.0, "high": 103.0, "low": 98.0, "close": 102.5, "volume": 1.1e8}
                                 for t in tickers}
    fixed, note = live.verify_last_day(px, days[-1], real)
    last = fixed[fixed["date"] == days[-1]]
    assert (last["close"] == 102.5).all() and (last["adj_close"] == 102.5).all() and (last["volume"] == 1.1e8).all()
    assert fixed[fixed["date"] < days[-1]].equals(px[px["date"] < days[-1]].astype({"volume": float}))   # earlier days untouched
    assert "12 of 12 closes corrected" in note
    ok = lambda tickers, day: {t: {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 3.1e7} for t in tickers}
    assert live.verify_last_day(px, days[-1], ok)[0]["close"].eq(100.0).all()           # a finished, matching day stays
    dropped, note = live.verify_last_day(px, days[-1], lambda tickers, day: {})          # no Alpaca: volume decides
    assert dropped["date"].max() == days[-2] and "unfinished" in note
    full = px.assign(volume=1e8)
    assert live.verify_last_day(full, days[-1], lambda tickers, day: {})[0].equals(full)
    # a file saved before the check existed is corrected once, on the next start
    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(live, "FILE", tmp_path / "prices.parquet")
    px.to_parquet(tmp_path / "prices.parquet", index=False)
    assert live.recheck(bars=real) is True
    assert live.load().query("date == @days[-1]")["close"].eq(102.5).all()
    assert live.recheck(bars=real) is False                                              # done once
    assert alpaca_bars_parse_ok()


def alpaca_bars_parse_ok():
    from src.ingest import alpaca_live
    alpaca_live.BUDGET = alpaca_live.Budget(150)
    pages = {None: {"bars": {"BRK.B": [{"t": "2026-11-18T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 10}]},
                    "next_page_token": "p2"},
             "p2": {"bars": {"NVDA": [{"t": "2026-11-18T05:00:00Z", "o": 159.19, "h": 159.7, "l": 150.4, "c": 150.96, "v": 349791393}],
                             "OLD": [{"t": "2026-11-17T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}]}, "next_page_token": None}}
    asked = []
    def get(url, params, headers):
        asked.append(params)
        return pages[params.get("page_token")]
    monkey = alpaca_live._headers
    alpaca_live._headers = lambda: {}
    try:
        got = alpaca_live.daily_bars(["BRK-B", "NVDA", "OLD"], "2026-11-18", get=get)
    finally:
        alpaca_live._headers = monkey
    return (set(got) == {"BRK-B", "NVDA"} and got["NVDA"]["close"] == 150.96 and asked[0]["feed"] == "sip"
            and asked[0]["symbols"] == "BRK.B,NVDA,OLD" and len(asked) == 2)


def test_todays_prices_are_only_the_day_after_the_last_close():
    """quotes() must report a bar only if it is newer than the last finished day, with the right previous close."""
    from src.ingest import live
    last = live.last_close_day()
    done = pd.bdate_range(end=last, periods=5)
    today = last + pd.to_timedelta(3 if last.dayofweek == 4 else 1, unit="D")

    def frame(days, closes):
        return pd.DataFrame({"Open": closes, "High": [c + 1 for c in closes], "Low": [c - 1 for c in closes], "Close": closes,
                             "Adj Close": closes, "Volume": [1e6] * len(closes)}, index=pd.DatetimeIndex(days).tz_localize("America/New_York"))

    def fake(ticker, start):
        if ticker == "OPEN":                                   # has traded today
            return frame(list(done) + [today], [100, 101, 102, 103, 104, 106.5])
        if ticker == "SHUT":                                   # nothing yet today
            return frame(done, [50, 51, 52, 53, 54])
        raise ConnectionError("no answer")

    q = live.quotes(["OPEN", "SHUT", "BOOM"], fetch=fake, pause=0.001)
    assert list(q) == ["OPEN"]
    assert q["OPEN"]["date"] == f"{today:%Y-%m-%d}" and q["OPEN"]["last"] == 106.5 and q["OPEN"]["prev"] == 104


def test_market_hours():
    from src.ingest import live
    ny = lambda s: pd.Timestamp(s, tz="America/New_York")
    assert live.market_state(ny("2026-11-16 09:29"))["open"] is False
    assert live.market_state(ny("2026-11-16 09:30"))["open"] is True
    assert live.market_state(ny("2026-11-16 16:00"))["open"] is False
    # before the open on a Monday it opens the same day; on Friday evening and at the weekend, on Monday
    assert live.market_state(ny("2026-11-16 05:00"))["next_open"] == "2026-11-16T14:30:00Z"
    assert live.market_state(ny("2026-11-13 18:00"))["next_open"] == "2026-11-16T14:30:00Z"
    assert live.market_state(ny("2026-11-15 12:00"))["next_open"] == "2026-11-16T14:30:00Z"


def test_analyst_view_is_read_defensively_and_kept_for_a_day(tmp_path, monkeypatch):
    """Yahoo's analyst fields differ between library versions and stocks: every part is optional, a failed
    fetch falls back to the saved copy, and each day's numbers are added to a history for later study."""
    from src.ingest import analysts

    class New:                                             # newer yfinance: dedicated price-target field
        analyst_price_targets = {"current": 100.0, "low": 80.0, "mean": 120.0, "median": 118.0, "high": 150.0}
        recommendations_summary = pd.DataFrame({"period": ["-1m", "0m"], "strongBuy": [1, 5], "buy": [2, 10], "hold": [3, 4],
                                                "sell": [0, 1], "strongSell": [0, 0]})
        earnings_history = pd.DataFrame({"epsActual": [1.0, 1.2, float("nan")], "epsEstimate": [0.9, 1.3, 1.1]},
                                        index=pd.to_datetime(["2026-03-31", "2026-06-30", "2026-09-30"]))

    got = analysts.parse(New())
    assert got["target"] == {"low": 80.0, "mean": 120.0, "median": 118.0, "high": 150.0, "analysts": None}
    assert got["ratings"] == {"strongBuy": 5, "buy": 10, "hold": 4, "sell": 1, "strongSell": 0}      # the current month's row
    assert got["eps"] == [{"quarter": "2026-03-31", "actual": 1.0, "estimate": 0.9}, {"quarter": "2026-06-30", "actual": 1.2, "estimate": 1.3}]

    class Old:                                             # older yfinance: only the company summary has targets
        info = {"targetLowPrice": 8, "targetMeanPrice": 12, "targetHighPrice": 15, "numberOfAnalystOpinions": 7}

        @property
        def analyst_price_targets(self):
            raise AttributeError("not in this version")

    got = analysts.parse(Old())
    assert got["target"]["mean"] == 12.0 and got["target"]["analysts"] == 7 and got["ratings"] is None and got["eps"] == []
    assert analysts.parse(object()) == {"target": None, "ratings": None, "eps": []}                   # nothing at all

    monkeypatch.setattr(analysts, "DIR", tmp_path)
    calls = []

    def fetcher(t):
        calls.append(t)
        if len(calls) == 3:
            raise ConnectionError("no internet")
        return analysts.parse(New())

    day = 86400
    first = analysts.get("AAA", fetcher, now=10 * day)
    assert first["target"]["mean"] == 120.0 and len(first["history"]) == 1
    assert analysts.get("AAA", fetcher, now=10 * day + 3600) == first and calls == ["AAA"]            # same day: saved copy
    assert len(analysts.get("AAA", fetcher, now=11 * day + 60)["history"]) == 2                       # next day: fetched again
    assert analysts.get("AAA", fetcher, now=12 * day + 120)["date"] == "1970-01-12"                   # failed: yesterday's copy
    assert "error" in analysts.get("BBB", lambda t: {"target": None, "ratings": None, "eps": []}, now=10 * day)


def test_daily_prices_are_joined_to_the_research_history_without_a_jump():
    """Scoring continues each stock's research prices with the daily closing prices. The two sources use
    different adjustment scales, so a careless join would create a fake one-day return."""
    from src.models.production import splice
    d = pd.bdate_range("2026-01-05", periods=8)
    frozen = pd.concat([
        pd.DataFrame({"date": d[:5], "ticker": "AAA", "close": [100, 101, 102, 103, 104.0], "adj_close": [50, 50.5, 51, 51.5, 52.0],
                      "volume": 1e6, "split_factor": 1.0}),
        pd.DataFrame({"date": d[:5], "ticker": "SPL", "close": [400, 404, 408, 412, 416.0], "adj_close": [400, 404, 408, 412, 416.0],
                      "volume": 1e6, "split_factor": 1.0}),
        pd.DataFrame({"date": d[:3], "ticker": "OLD", "close": 10.0, "adj_close": 10.0, "volume": 1e6, "split_factor": 1.0})])
    live = pd.concat([
        # same stock, live adjusted prices on another scale (x1.5), three new days: +1% a day
        pd.DataFrame({"date": d[2:], "ticker": "AAA", "close": [102, 103, 104, 105.04, 106.0904, 107.151304],
                      "adj_close": np.array([51, 51.5, 52, 52.52, 53.0452, 53.575652]) * 1.5, "volume": 2e6}),
        # a 4-for-1 split after the research data was frozen: live closes are a quarter of the research ones
        pd.DataFrame({"date": d[3:], "ticker": "SPL", "close": [103, 104, 105, 106, 107.0], "adj_close": [103, 104, 105, 106, 107.0], "volume": 4e6}),
        # a stock the research data has never seen
        pd.DataFrame({"date": d[5:], "ticker": "NEW", "close": [20, 21, 22.0], "adj_close": [20, 21, 22.0], "volume": 3e6})])
    out = splice(frozen, live).sort_values(["ticker", "date"])
    a = out[out["ticker"] == "AAA"]
    assert len(a) == 8 and not a["date"].duplicated().any()
    r = np.log(a["adj_close"]).diff().dropna()
    assert np.allclose(r.iloc[-3:], np.log(1.01), atol=1e-9)                 # the new days carry the live returns
    assert abs(r.iloc[3] - np.log(52 / 51.5)) < 1e-9                         # and there is no jump at the join
    assert a["close"].iloc[-1] == 107.151304 and (a["split_factor"] == 1).all()
    sp = out[out["ticker"] == "SPL"]
    assert sp["split_factor"].iloc[5] == 4.0 and (sp["split_factor"].drop(sp.index[5]) == 1).all()   # split recorded once
    assert abs(np.log(sp["adj_close"]).diff().iloc[5] - np.log(105 / 104)) < 1e-9
    assert len(out[out["ticker"] == "OLD"]) == 3 and len(out[out["ticker"] == "NEW"]) == 3
    assert splice(frozen, None).equals(frozen[["date", "ticker", "close", "adj_close", "volume", "split_factor"]])


def test_saved_model_gives_the_same_forecasts_as_the_trained_one(tmp_path):
    """Daily scoring runs the neural net in plain numpy from a saved file; it must match PyTorch."""
    pytest.importorskip("torch")
    from src.models.ensemble import MLPSeeds
    from src.models import production as P
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(-0.5, 0.5, (3000, 6)), columns=list("abcdef"))
    X.iloc[::7, 2] = np.nan                                                   # missing inputs count as 0, as in training
    y = 0.02 * X["a"].fillna(0) - 0.01 * X["d"] + rng.normal(0, 0.02, len(X))
    model = MLPSeeds(epochs=2).fit(X, y, dates=np.repeat(np.arange(100), 30))
    file = tmp_path / "m.npz"
    P.save({20: P.export_mlp(model)}, {"name": "t", "features": list(X.columns)}, file)
    meta, nets = P.load(file)
    assert meta["features"] == list("abcdef") and list(nets) == [20] and len(nets[20]) == 3
    assert np.allclose(P.forward(nets[20], X.values), model.predict(X), atol=1e-6)
    assert P.load(tmp_path / "missing.npz") == (None, None)


def test_alpaca_news_download_keeps_our_stocks_and_benzinga_only(tmp_path, monkeypatch):
    """Months are saved one by one and skipped on a second run; the merged file has the columns the news
    features read, tickers in our spelling, no article about other stocks and no late-arriving publisher."""
    from src.features.news import news_features
    from src.ingest import alpaca_news as A
    (tmp_path / "raw").mkdir()
    (tmp_path / "clean").mkdir()
    monkeypatch.setattr(A, "path", lambda k: tmp_path / k)
    pd.DataFrame({"id": [1], "created_utc": pd.to_datetime(["2020-01-02"], utc=True), "title": ["old"], "teaser": [""],
                  "tickers": ["AAPL"], "channels": [""], "url": [""]}).to_parquet(tmp_path / "clean" / "news_articles.parquet")
    calls = []

    def fake(params):
        calls.append(params)
        page = int(params.get("page_token", 0))
        day = pd.Timestamp(params["start"][:10]) + pd.to_timedelta(page, unit="D")
        asked = set(params["symbols"].split(","))                 # the service returns only articles naming these
        news = [{"id": int(f"{day:%y%m%d}") * 100 + i, "headline": f"<b>Apple</b> beats &amp; raises {i}", "summary": "Strong  quarter",
                 "created_at": f"{day:%Y-%m-%d}T1{i % 9}:30:00Z", "symbols": [["AAPL"], ["MSFT", "BRK.B"], ["ZZZZ"], []][i % 4],
                 "source": ["benzinga", "", "fiscal.ai"][i % 3], "url": None} for i in range(12)]
        news = [n for n in news if set(n["symbols"]) & asked]
        if page == 0 and params["start"].startswith("2024-03"):     # one re-published article from years earlier
            news.append({"id": 1, "headline": "old", "summary": "", "created_at": "2012-04-17T10:00:00Z",
                         "symbols": ["AAPL"], "source": "benzinga", "url": None})
        return {"news": news, "next_page_token": str(page + 1) if page < 2 else None}

    monkeypatch.setattr(A, "_get", fake)
    A.download("2024-03", "2024-04")
    assert sorted(f.name for f in (tmp_path / "raw" / "news_alpaca").glob("*.parquet")) == ["2024-03.parquet", "2024-04.parquet"]
    first = len(calls)
    assert first >= 6 and all("BRK.B" in c["symbols"] or "AAPL" in c["symbols"] or "MSFT" in c["symbols"] or c["symbols"] for c in calls)
    assert any("BRK.B" in c["symbols"].split(",") for c in calls)   # asked in Alpaca's spelling
    A.download("2024-03", "2024-04")
    assert len(calls) == first                                     # finished months are not asked for again

    k = A.combine()
    assert (tmp_path / "clean" / "news_articles_benzinga_plan.parquet").exists()      # the earlier file is kept once
    saved = pd.read_parquet(tmp_path / "clean" / "news_articles.parquet")
    assert list(saved.columns) == ["id", "created_utc", "title", "teaser", "tickers", "channels", "url", "source"]
    assert set(saved["source"]) == {"benzinga", ""} and saved["id"].is_unique and len(saved) == len(k)
    assert set(",".join(saved["tickers"]).split(",")) == {"AAPL", "MSFT", "BRK-B"}
    assert saved["title"].iloc[0].startswith("Apple beats & raises") and saved["teaser"].iloc[0] == "Strong quarter"
    assert str(saved["created_utc"].dt.tz) == "UTC"
    assert saved["created_utc"].min() >= pd.Timestamp("2024-03-01", tz="UTC")   # nothing before the first month asked for

    scores = pd.DataFrame({"id": saved["id"], "score": 0.5})
    nf = news_features(saved, scores, pd.bdate_range("2024-02-01", "2024-05-10"), ["AAPL", "MSFT", "BRK-B"], False)
    assert nf["news_sent_5d"].max() == pytest.approx(0.5) and nf["news_cnt_5d"].max() > 0


def test_sector_from_sec_industry_code():
    """The dashboard's sector filter: SEC industry codes of well-known companies land in the expected sector."""
    from scripts.export_dashboard import sic_sector
    expected = {"3674": "Technology", "3571": "Technology", "7372": "Technology", "2834": "Health care", "3841": "Health care",
                "6324": "Health care", "6021": "Financials", "6798": "Real estate", "2911": "Energy", "1311": "Energy",
                "4911": "Utilities", "4011": "Industrials", "3721": "Industrials", "2840": "Consumer staples",
                "5331": "Consumer staples", "5961": "Consumer cyclical", "3711": "Consumer cyclical", "5812": "Consumer cyclical",
                "4813": "Communication", "2810": "Materials"}
    assert {c: sic_sector(c) for c in expected} == expected
    assert sic_sector("7389", "V") == "Financials" and sic_sector(None) is None and sic_sector("x") is None



def test_dashboard_login_blocks_requests_without_the_password(tmp_path):
    """On a server every page and data request needs the password; a wrong or missing one gets 401."""
    import base64, functools, http.server, threading, urllib.request, urllib.error
    from scripts import run_dashboard as rd
    assert rd.authorized(None, "")                                      # no password set: open (own computer)
    good = "Basic " + base64.b64encode(b"anyone:s3cret pass").decode()
    assert rd.authorized(good, "s3cret pass")
    assert not rd.authorized("Basic " + base64.b64encode(b"anyone:wrong").decode(), "s3cret pass")
    assert not rd.authorized(None, "s3cret pass") and not rd.authorized("Basic !!notbase64", "s3cret pass")
    (tmp_path / "index.html").write_text("hello", encoding="utf-8")
    H = type("H", (rd.Handler,), {"password": "s3cret pass"})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    try:
        for path in ("", "api/today"):
            try:
                urllib.request.urlopen(url + path, timeout=5)
                raise AssertionError("opened without a password")
            except urllib.error.HTTPError as e:
                assert e.code == 401 and "Basic" in e.headers["WWW-Authenticate"]
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": good}), timeout=5)
        assert r.status == 200 and r.read() == b"hello" and r.headers["X-Robots-Tag"] == "noindex, nofollow"
        r = urllib.request.urlopen(url + "robots.txt", timeout=5)          # served even with a login
        assert r.read() == b"User-agent: *\nDisallow: /\n"
        H.password = ""                                                    # no password: open to anyone
        assert urllib.request.urlopen(url, timeout=5).read() == b"hello"
    finally:
        srv.shutdown()


def test_holdout_test_trains_before_2025_and_scores_only_2025_on(tmp_path, monkeypatch):
    """The one-time final test: one model, trained only on targets that ended before 1 Jan 2025 (with the 60-day
    gap), scored only on dates from 1 Jan 2025. And the Kaggle job refuses to run it twice."""
    import shutil
    from src.folds import holdout_fold
    dates = pd.Series(pd.bdate_range("2004-01-01", "2026-10-30"))
    f = holdout_fold(dates, 60, "2025-01-01")
    idx = pd.DatetimeIndex(dates)
    assert f.test_start == pd.Timestamp("2025-01-01") and f.test_end == pd.Timestamp("2026-10-30")
    assert idx.get_loc(f.test_start) - idx.get_loc(f.train_end) == 61
    r = run("synthetic", "momentum", n_stocks=30, train_step=5, name="pytest_holdout_HOLDOUT", verbose=False,
            horizon=20, holdout_test=True)
    p = pd.read_parquet(r["out"] / "predictions.parquet")
    assert p["date"].min() >= pd.Timestamp("2025-01-01") and set(p["fold"]) == {2025, 2026}
    assert r["metrics"].set_index("model").loc["xgboost", "rank_ic"] > 0.03     # the planted signal is found there too
    # run-once guard: a holdout result on disk blocks a second run
    from scripts import kaggle_cloud as kc
    assert kc.holdout_steps(again=True) == kc.HOLDOUT_STEPS
    try:
        kc.holdout_steps()
        raise AssertionError("a second holdout run was allowed")
    except SystemExit as e:
        assert "already been run" in str(e)
    finally:
        shutil.rmtree(r["out"], ignore_errors=True)


def test_range_fit_key_ignores_line_endings_and_file_times(tmp_path):
    """The range fit saved on the Windows PC must be reused on the Linux server: Git gives the same CSV different
    line endings there, and copying changes file times."""
    import os
    from scripts.export_dashboard import fingerprint
    a, b = tmp_path / "win" / "universe.csv", tmp_path / "linux" / "universe.csv"
    a.parent.mkdir(); b.parent.mkdir()
    a.write_bytes(b"ticker,type\r\nAAPL,stock\r\n")
    b.write_bytes(b"ticker,type\nAAPL,stock\n")
    assert fingerprint(a)[1:] == fingerprint(b)[1:]
    b.write_bytes(b"ticker,type\nMSFT,stock\n")
    assert fingerprint(a)[1:] != fingerprint(b)[1:]                    # a real change still counts
    p = tmp_path / "prices.parquet"
    p.write_bytes(b"x" * 100)
    before = fingerprint(p)
    os.utime(p, (1, 1))
    assert fingerprint(p) == before


def test_past_calls_on_chart_use_only_top_and_bottom_fifth_and_score_them_after_the_window(tmp_path, monkeypatch):
    """The chart shows the model's own past calls: only top- and bottom-fifth ranks, and a result only once the
    look-ahead window has ended (stock return minus SPY's over the next h trading days)."""
    from scripts import export_dashboard as ed
    monkeypatch.setattr(ed, "ROOT", tmp_path)
    days = pd.bdate_range("2026-09-01", periods=40)
    px = pd.concat([pd.DataFrame({"ticker": t, "date": days, "adj_close": 100 * g ** np.arange(40)})
                    for t, g in (("UP", 1.01), ("DN", 0.99), ("MID", 1.0))], ignore_index=True)
    spy = pd.DataFrame({"ticker": "SPY", "date": days, "adj_close": 100.0})
    log = tmp_path / "data" / "live" / "forecasts"
    log.mkdir(parents=True)
    for d in (days[0], days[30]):          # the second is too recent for a 20-day result
        pd.DataFrame({"asof": f"{d:%Y-%m-%d}", "ticker": ["UP", "MID", "DN"], "horizon": 20, "score": [0, 0, 0],
                      "pct": [0.95, 0.5, 0.05], "pos": [1, 2, 3], "n": 3, "expected_excess": 0.0, "close": 1.0}
                     ).to_csv(log / f"{d:%Y-%m-%d}.csv", index=False)
    c = ed.past_calls(px, spy, days[0])
    assert set(c) == {"UP", "DN"}                                           # the middle stock made no call
    up = c["UP"]["20"]
    assert up[0][:3] == [f"{days[0]:%Y-%m-%d}", "top", 10] and up[0][3] == pytest.approx(1.01 ** 20 - 1, abs=1e-4)
    assert c["DN"]["20"][0][1] == "bottom" and c["DN"]["20"][0][3] < 0


def test_iex_snapshots_give_todays_price_against_our_own_close(monkeypatch):
    """Alpaca IEX snapshots -> the same quote shape as Yahoo's. The day's change is measured from OUR last close
    (IEX's previous close is only IEX's last trade); IEX volume is not passed off as the day's volume; a stock with
    no trade since the last finished day gives nothing; tickers with '-' are asked for with '.'."""
    from src.ingest import alpaca_live as al
    monkeypatch.setattr(al, "_headers", lambda: {})
    al.BUDGET = al.Budget(100)
    seen = {}

    def fake(url, params, headers):
        seen["symbols"] = params["symbols"]
        return {"NVDA": {"latestTrade": {"t": "2026-11-18T17:15:02.5Z", "p": 150.0},
                         "dailyBar": {"t": "2026-11-18T05:00:00Z", "o": 156.0, "h": 157.0, "l": 149.5, "c": 150.0, "v": 900},
                         "prevDailyBar": {"t": "2026-11-17T05:00:00Z", "c": 155.0}},
                "BRK.B": {"latestTrade": {"t": "2026-11-17T20:59:59Z", "p": 480.0}}}
    q = al.snapshots(["NVDA", "BRK-B"], {"NVDA": 155.46, "BRK-B": 481.0}, "2026-11-17", get=fake)
    assert seen["symbols"] == "NVDA,BRK.B"
    assert set(q) == {"NVDA"}                                   # BRK-B's last trade was on the finished day
    n = q["NVDA"]
    assert n["date"] == "2026-11-18" and n["last"] == 150.0 and n["prev"] == 155.46 and n["src"] == "iex"
    assert (n["open"], n["high"], n["low"], n["volume"]) == (156.0, 157.0, 149.5, 0)
    # the call budget: no more requests than allowed in a minute
    b = al.Budget(2)
    assert b.take() and b.take() and not b.take()


def test_market_clock_from_alpaca_knows_holidays(monkeypatch):
    """With Alpaca keys the open/closed state comes from Alpaca's clock (which knows holidays), in the same shape."""
    from src.ingest import alpaca_live as al, live
    monkeypatch.setattr(al, "available", lambda: True)
    monkeypatch.setattr(al, "clock", lambda: {"timestamp": "2026-11-26T10:00:00-05:00", "is_open": False,
                                             "next_open": "2026-11-27T09:30:00-05:00", "next_close": "2026-11-27T13:00:00-05:00"})
    st = live.market_state()                                    # Thanksgiving: a weekday, but closed
    assert st["open"] is False and st["next_open"] == "2026-11-27T14:30:00Z" and st["clock"] == "alpaca"


def test_flags_low_confidence_and_pinned_price():
    from src.models import flags
    assert flags.low_confidence(0.05, 600) is None
    lc = flags.low_confidence(0.40, 120)
    assert lc and len(lc["why"]) == 2 and lc["days"] == 120
    rng = np.random.default_rng(1)
    normal = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300)))             # about 32% a year throughout
    assert flags.pinned(normal) is None
    deal = normal.copy()
    deal[-20:] = deal[-21] * np.exp(np.cumsum(rng.normal(0, 0.002, 20)))    # last month: almost still
    p = flags.pinned(deal)
    assert p and p["ratio"] < 0.35 and p["vol20"] < 0.12
    assert flags.pinned(normal[:50]) is None                                # too short to judge


def test_model_versions_promote_only_after_checks_and_roll_back(tmp_path, monkeypatch):
    from src.models import production as prod
    from src.models import versions as v
    monkeypatch.setattr(prod, "MODEL", tmp_path / "latticeiq_v1.npz")
    for name, val in (("DIR", tmp_path), ("CANDIDATES", tmp_path / "candidates"), ("ARCHIVE", tmp_path / "archive"),
                      ("HISTORY", tmp_path / "history.json")):
        monkeypatch.setattr(v, name, val)
    rng = np.random.default_rng(0)
    feats = [f"f{i}" for i in range(6)]

    def make(file, through, ics, features=feats):
        net = [{"W": [rng.normal(size=(4, len(features))), rng.normal(size=(1, 4))], "b": [np.zeros(4), np.zeros(1)],
                "mu": 0.0, "sd": 1.0}]
        meta = {"name": "LatticeIQ", "version": "1.0", "features": features, "trained_through": through,
                "created": f"{through}T05:00:00Z", "horizons": {str(h): {"k": 0.5, "val_ic": ic} for h, ic in zip((5, 20), ics)}}
        meta["id"] = v.model_id(meta)
        prod.save({5: net, 20: net}, meta, file)
        return meta["id"]

    first = make(prod.MODEL, "2026-10-30", (0.03, 0.04))
    good = make(tmp_path / "good.npz", "2026-11-27", (0.029, 0.045))
    worse = make(tmp_path / "worse.npz", "2026-11-27", (0.01, 0.045))           # 5-day skill fell by 0.02
    other = make(tmp_path / "other.npz", "2026-11-27", (0.03, 0.04), feats + ["f6"])
    older = make(tmp_path / "older.npz", "2026-09-30", (0.03, 0.04))
    assert all(ok for _, ok, _ in v.check(tmp_path / "good.npz"))
    for f, name in (("worse", "skill 5d"), ("other", "same inputs"), ("older", "newer data")):
        assert not dict((n, o) for n, o, _ in v.check(tmp_path / f"{f}.npz"))[name]
    assert not v.promote(tmp_path / "worse.npz") and v.model_id(prod.load()[0]) == first     # refused: unchanged
    assert v.promote(tmp_path / "good.npz") and v.model_id(prod.load()[0]) == good
    assert (tmp_path / "archive" / f"{first}.npz").exists()
    assert v.rollback() and v.model_id(prod.load()[0]) == first
    assert not v.rollback()                                                  # nothing before the first model
    assert [e["action"] for e in v.history()] == ["promote", "rollback"]
    assert other and older and worse


def test_event_inputs_count_filings_only_once_public():
    from src.features.events import event_features, usable_dates
    ev = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA", "BBB"],
        "filed": pd.to_datetime(["2020-03-02", "2020-03-04", "2020-06-01", "2020-03-02"]),
        "accepted": pd.to_datetime(["2020-03-02T14:00:00Z", "2020-03-04T21:30:00Z", None, "2020-03-02T14:00:00Z"], utc=True),
        "ev_earnings": [True, False, True, False], "ev_restructuring": [False, True, False, False],
        "ev_restatement": [False, False, False, True], "ev_management_change": [False, True, False, False]})
    u = usable_dates(ev)
    assert u.iloc[0] == pd.Timestamp("2020-03-02")          # 9 am New York: counts at that day's close
    assert u.iloc[1] == pd.Timestamp("2020-03-05")          # 4:30 pm New York: counts from the next day
    assert u.iloc[2] == pd.Timestamp("2020-06-02")          # no time stamp: the day after filing
    days = pd.bdate_range("2020-02-24", "2020-06-30")
    idx = pd.DataFrame([(d, t) for d in days for t in ("AAA", "BBB", "CCC")], columns=["date", "ticker"])
    f = event_features(ev, idx, rank=False).set_index(["date", "ticker"])
    assert f.at[(pd.Timestamp("2020-03-02"), "AAA"), "ev_days_since_earn"] == 0.0
    assert f.at[(pd.Timestamp("2020-02-28"), "AAA"), "ev_count_30"] == 0          # nothing public yet
    assert np.isnan(f.at[(pd.Timestamp("2020-02-28"), "AAA"), "ev_days_since_earn"])
    assert f.at[(pd.Timestamp("2020-03-04"), "AAA"), "ev_neg_90"] == 0            # filed after the close that day
    assert f.at[(pd.Timestamp("2020-03-05"), "AAA"), "ev_neg_90"] == 1
    assert f.at[(pd.Timestamp("2020-03-05"), "AAA"), "ev_mgmt_180"] == 1
    assert f.at[(pd.Timestamp("2020-06-01"), "AAA"), "ev_days_since_earn"] == pytest.approx(np.log1p(91))
    assert f.at[(pd.Timestamp("2020-06-02"), "AAA"), "ev_days_since_earn"] == 0.0  # the new report, from its day
    assert f.at[(pd.Timestamp("2020-03-03"), "BBB"), "ev_severe_365"] == 1
    assert f.loc[(slice(None), "CCC"), "ev_count_30"].isna().all()                # unmatched company stays empty
    later = event_features(ev[ev["filed"] < "2020-05-01"], idx, rank=False).set_index(["date", "ticker"])
    early = f.index.get_level_values("date") < pd.Timestamp("2020-05-01")
    pd.testing.assert_frame_equal(f[early], later[early])                         # later filings change nothing earlier


def test_drivers_name_the_family_that_moved_the_score():
    from src.models import drivers as dr
    from src.models.production import forward
    feats = ["ret_20", "ret_60", "f_earnings_yield", "f_roe", "sr_ret_20", "vol_60"]
    W1 = np.zeros((2, 6), dtype=np.float32); W1[0, 2] = 1.0; W1[1, 2] = -1.0         # only valuation matters
    net = [{"W": [W1, np.array([[1.0, -1.0]], dtype=np.float32)], "b": [np.zeros(2), np.zeros(1)], "mu": 0.0, "sd": 1.0}]
    X = np.random.default_rng(0).uniform(-0.5, 0.5, size=(50, 6)).astype(np.float32)
    names, C = dr.contributions(forward, net, X, feats)
    assert dr.family("sr_ret_20") == "Sector and peers" and dr.family("ev_neg_90") == "Company filings (8-K)"
    j = names.index("Valuation")
    assert np.allclose(np.delete(C, j, axis=1), 0) and np.abs(C[:, j]).max() > 0.5
    hi = int(np.argmax(X[:, 2]))
    assert dr.top(names, C[hi])[0][0] == "Valuation" and dr.top(names, C[hi])[0][1] > 0
    assert dr.label("sr_f_roe") == "return on equity within its sector"
    # every input the models can use has a readable family, so the site never shows "Other"
    from scripts.run_experiment import FUND_FEATURES, LONG_FEATURES, PRICE_FEATURES, SECTOR_FEATURES
    from src.features.events import EVENT_FEATURES
    from src.features.extra import EXTRA_FEATURES
    from src.features.insiders import INSIDER_FEATURES
    every = PRICE_FEATURES + FUND_FEATURES + SECTOR_FEATURES + list(LONG_FEATURES) + EXTRA_FEATURES + INSIDER_FEATURES + EVENT_FEATURES
    assert [f for f in every if dr.family(f) == "Other"] == []
    assert all(dr.label(f) != f for f in EXTRA_FEATURES)


def test_breakdown_splits_by_size_and_compares_runs_date_by_date():
    from src.eval import breakdown as bd
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2015-01-01", periods=300)
    tick = [f"S{i}" for i in range(60)]
    rows = [(d, t, 1e6 * (i + 1), 100 + rng.normal()) for d in days for i, t in enumerate(tick)]
    px = pd.DataFrame(rows, columns=["date", "ticker", "volume", "close"]).assign(adj_close=lambda x: x["close"])
    spy = pd.DataFrame({"date": days, "ticker": "SPY", "volume": 1e9, "close": 100 * np.exp(np.cumsum(rng.normal(0, .01, 300)))})
    px = pd.concat([px, spy.assign(adj_close=spy["close"])], ignore_index=True)
    ev = [d for d in days[80:280:5]]
    p = pd.DataFrame([(d, t) for d in ev for t in tick], columns=["date", "ticker"])
    size = p["ticker"].str[1:].astype(int)
    p["y_true"] = rng.normal(0, 0.05, len(p))
    skill = np.where(size >= 40, 1.0, 0.0)                     # the model knows the biggest third only
    p["y_pred"] = skill * p["y_true"] + rng.normal(0, 0.05, len(p))
    lab = bd.label(p, px, "SPY", 20)
    t = bd.breakdown(lab, 3).set_index(["split", "group"])
    assert t.loc[("size", "largest third"), "rank_ic"] > 0.5 > abs(t.loc[("size", "smallest third"), "rank_ic"]) + 0.4
    assert {"calm market", "normal market", "stressed market"} <= set(lab["mood"].dropna())
    worse = p.assign(y_pred=rng.normal(0, 0.05, len(p)))
    pr = bd.paired(bd.label(worse, px, "SPY", 20), lab, 3).set_index(["split", "group"])
    assert pr.loc[("all", "all"), "diff"] > 0.2 and pr.loc[("all", "all"), "paired_t"] > 2


def test_rolling_window_trains_only_on_recent_years():
    from scripts import run_experiment as rx
    seen = []
    real = rx.fit_shrunk

    def spy(name, train, *a, **k):
        seen.append((train["date"].min(), train["date"].max()))
        return real(name, train, *a, **k)
    rx.fit_shrunk = spy
    try:
        rx.run("synthetic", "momentum", ("random_walk", "ridge"), 20, n_stocks=30, train_step=10, verbose=False,
               name="pytest_window", window_years=3)
    finally:
        rx.fit_shrunk = real
    assert seen and all((hi - lo).days <= 3 * 366 for lo, hi in seen)


def test_shadow_scores_only_finished_windows_against_the_market():
    from scripts.shadow import outcomes, summary
    days = pd.bdate_range("2026-11-02", periods=12)
    rows = [(d, "SPY", 100.0) for d in days]
    for k in range(25):
        rows += [(d, f"S{k}", 50 * (1 + 0.001 * (k - 12) * i)) for i, d in enumerate(days)]
    ext = pd.DataFrame(rows, columns=["date", "ticker", "adj_close"])
    ranks = pd.DataFrame([(d, f"S{k}", 5, k / 24) for d in days[:9] for k in range(25)], columns=["date", "ticker", "horizon", "pct"])
    o = outcomes(ranks, ext, "SPY")
    assert set(o["date"]) == set(days[:7])                       # days 8 and 9 still have open 5-day windows
    s = summary(o)
    assert s["ic"].mean() > 0.99 and s["top"] == 1.0 and s["bottom"] == 0.0


def test_extra_inputs_use_only_the_past_and_compute_as_described():
    from src.features.extra import EXTRA_FEATURES, extra_features
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2014-01-01", periods=1500)
    rows = []
    for k, t in enumerate(["SPY"] + [f"S{i}" for i in range(8)]):
        px = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01 + 0.002 * k, len(days))))
        rows.append(pd.DataFrame({"date": days, "ticker": t, "adj_close": px, "volume": rng.integers(1e5, 1e6, len(days)).astype(float)}))
    prices = pd.concat(rows, ignore_index=True)
    sic = {f"S{i}": 35 if i < 4 else 60 for i in range(8)}
    f = extra_features(prices, "SPY", sic).set_index(["date", "ticker"])
    cut = days[1100]
    changed = prices.copy()
    later = changed["date"] > cut
    changed.loc[later, "adj_close"] *= rng.uniform(0.5, 2.0, later.sum())          # scramble the future
    g = extra_features(changed, "SPY", sic).set_index(["date", "ticker"])
    early = f.index.get_level_values("date") <= cut
    pd.testing.assert_frame_equal(f[early], g[early])
    s0 = prices[prices["ticker"] == "S0"].set_index("date")["adj_close"]
    d = days[900]
    assert f.at[(d, "S0"), "hi52"] == pytest.approx(s0[d] / s0.loc[:d].tail(252).max() - 1)
    assert f.at[(d, "S0"), "max_21"] == pytest.approx(s0.pct_change().loc[:d].tail(21).max())
    mom = {t: (lambda s: s.shift(21)[d] / s.shift(126)[d] - 1)(prices[prices["ticker"] == t].set_index("date")["adj_close"]) for t in sic}
    assert f.at[(d, "S0"), "ind_mom"] == pytest.approx(np.mean([mom[t] for t in ("S1", "S2", "S3")]))   # peers only, not itself
    assert f.loc[(slice(None), "S0"), "season"].loc[: days[260]].isna().all()       # needs two past years first
    assert set(EXTRA_FEATURES) <= set(f.columns)


def test_live_record_keeps_each_models_forecasts_apart(tmp_path, monkeypatch):
    from src.models import live_record as lr
    from src.models import production as prod
    assert prod.label({"version": "1.0"}) == "v1.0" and prod.label({"version": "1.2"}) == "v1.2"
    monkeypatch.setattr(lr, "RANKS", tmp_path / "fc"); monkeypatch.setattr(lr, "RANGES", tmp_path / "rg")
    (tmp_path / "fc").mkdir()
    days = pd.bdate_range("2026-11-02", periods=12)
    rows = [(d, "SPY", 100.0, 100.0) for d in days]
    for k in range(25):
        rows += [(d, f"S{k}", 50 * (1 + 0.001 * (k - 12) * i), 50 * (1 + 0.001 * (k - 12) * i)) for i, d in enumerate(days)]
    px = pd.DataFrame(rows, columns=["date", "ticker", "close", "adj_close"])
    old = pd.DataFrame([(f"{days[0]:%Y-%m-%d}", f"S{k}", 5, k, k / 24) for k in range(25)], columns=["asof", "ticker", "horizon", "score", "pct"])
    old.to_csv(tmp_path / "fc" / f"{days[0]:%Y-%m-%d}.csv", index=False)              # before 3 Dec: no model column = v1.0
    new = pd.DataFrame([(f"{days[1]:%Y-%m-%d}", f"S{k}", 5, -k, 1 - k / 24, "v1.2") for k in range(25)],
                       columns=["asof", "ticker", "horizon", "score", "pct", "model"])     # a model that ranks them backwards
    new.to_csv(tmp_path / "fc" / f"{days[1]:%Y-%m-%d}__v1.2.csv", index=False)
    a, b = lr.score(px, model="v1.0")["ranking"]["5"], lr.score(px, model="v1.2")["ranking"]["5"]
    assert a["days"] == 1 and a["rank_ic"] > 0.99 and b["days"] == 1 and b["rank_ic"] < -0.99

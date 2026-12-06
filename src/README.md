# src/: the library

All the reusable code: downloading data, building inputs, the models and how they are scored. Nothing here is run directly; the commands in [`../scripts/`](../scripts/README.md) call it. The system diagram in [`../docs/README.md`](../docs/README.md) shows where each part sits.

## Where is the model?

| You are looking for | File |
|---|---|
| **The ranking model in use** (v1.2 by default, v1.0 alongside): loads the saved weights, builds today's inputs, numpy forward pass × trust factor *k*, writes `rank.json` | [`models/production.py`](models/production.py) |
| **The neural net** (MLP 64 → 32, averaged over 3 seeds: `MLPForecaster`, `MLPSeeds`) | [`models/ensemble.py`](models/ensemble.py) |
| **The training recipe** (trust factor *k*, `fit_shrunk`) and the research panel (`build_panel`) | [`../scripts/run_experiment.py`](../scripts/run_experiment.py) |
| **The price-range model in use** (range model v2: volatility regression, up/down multipliers, earnings-aware) | [`models/vol_ranges.py`](models/vol_ranges.py) |
| **The inputs** the ranking model reads | [`features/price.py`](features/price.py), [`fundamentals.py`](features/fundamentals.py), [`sector.py`](features/sector.py), and for v1.2 [`extra.py`](features/extra.py) (44 + 6 + 2 long-term = 52 inputs) |
| **What the model predicts** (return minus SPY's) | [`targets.py`](targets.py) |
| **How every model is scored** (rank IC, Newey-West t, hit rate, Diebold-Mariano) | [`eval/metrics.py`](eval/metrics.py) |
| **The walk-forward split and the holdout lock** | [`folds.py`](folds.py) |

## Every file

### Top level

| File | Does |
|---|---|
| `config.py` | Loads `config/settings.yaml` and the keys in `.env`. Everything imports settings from here |
| `folds.py` | Walk-forward folds (train on earlier years, test the next) with a 60-day gap, and the locked 2025–26 holdout |
| `targets.py` | Future excess return of each stock against SPY over 5, 20 and 60 trading days |
| `universe.py` | Which tickers are stocks or funds, and when each stock was in the S&P 500 |

### `ingest/`: downloading data

| File | Source | Used by |
|---|---|---|
| `tiingo.py`, `yahoo.py` | Daily price history 2000–2026 | Research data (frozen) |
| `edgar.py` | SEC 10-K / 10-Q values with filing dates (fundamentals) | Research and daily |
| `sec_events.py` | SEC 8-K filings by event type | Research and daily (dashboard) |
| `insiders.py` | SEC Form 4 insider trades | Research (tested, out) |
| `fred.py` | Macro series with release dates | Research (tested, out) |
| `alpaca_news.py`, `benzinga.py` | News articles | Research (tested, out) |
| `alpaca_intraday.py` | 5-minute bars 2016–2026 → daily intraday volatility (`data/clean/intraday_rv.parquet`) | Range tests (5 Dec 2026) |
| `live.py` | Daily closing prices (last 3 years), checked against Alpaca | Daily |
| `alpaca_live.py` | Real-time prices (IEX), market clock, check of each day's close | Daily |
| `analysts.py` | Analyst price targets and ratings for one stock | Daily (dashboard) |

### `data/`

| File | Does |
|---|---|
| `clean.py` | Puts every ticker on SPY's trading calendar before inputs and targets are built |
| `synthetic.py` | Fake prices for the tests: pure noise, or a planted signal the model must find |

### `features/`: the model's inputs (all point in time)

| File | Inputs | In the model? |
|---|---|---|
| `price.py` | 17: momentum, reversal, volatility, beta, volume | v1.0 and v1.2 |
| `fundamentals.py` | 15: value, profitability, growth, earnings surprise, from SEC filings | v1.0 and v1.2 |
| `sector.py` | 12: sector momentum and each stock's position inside its sector | v1.0 and v1.2 |
| `extra.py` | 6: closeness to the 52-week high, residual momentum, biggest one-day gain in a month, same-month seasonality, price impact, industry momentum | v1.2 only |
| `LONG_FEATURES` in `scripts/run_experiment.py` | 2: return over the last 3 and 5 years | v1.2 only |
| `events.py` | SEC 8-K events | Tested, out |
| `insiders.py` | Insider purchases | Tested, out |
| `news.py` | News sentiment (FinBERT) | Tested, out |
| `macro.py` | VIX, yields, credit spread, CPI | Tested, out |
| `pretrained.py` | Kronos and TimesFM forecasts as inputs | Tested, out |

### `models/`

| File | Does | Status |
|---|---|---|
| `production.py` | Daily ranking from the saved model file | **In use** |
| `vol_ranges.py` | Price ranges | **In use** |
| `ensemble.py` | Neural net (the v1.0 / v1.2 model), LightGBM, Ridge, rank-average ensembles | Neural net in use; the rest compared |
| `drivers.py` | Groups the inputs into families a person can read ("Last month's move", "Sector and peers"…) to say why a stock ranks where it does | In use (dashboard) |
| `flags.py` | Two warnings next to a rank: low confidence (too little data) and pinned price (pending takeover) | In use (dashboard) |
| `live_record.py` | Scores every logged forecast once its window ends, per model | In use (Track record page) |
| `versions.py` | Checks a retrained model before it replaces the one in use; archive and rollback | In use |
| `xgb_model.py` | XGBoost return model | Compared, dropped |
| `random_walk.py` | "No change" baseline every model must beat | Baseline |
| `arima.py` | Per-stock ARIMA | Baseline for the report |
| `kronos_runner.py`, `timesfm_runner.py` | Pretrained forecasters, zero-shot | Compared, dropped |

### `eval/` and `news/`

| File | Does |
|---|---|
| `eval/metrics.py` | The only ranking scoring code: hit rate, rank IC with Newey-West t, long-short spread, Diebold-Mariano |
| `eval/breakdown.py` | Splits one run's forecasts by size, sector, market mood and trend: where a model works and where it fails |
| `news/sentiment.py` | FinBERT tone score for each headline |

# Architecture

How LatticeIQ turns raw data into forecasts, how it serves them every day, and how it avoids fooling itself. The overview, the component table, the server interface and the list of data files are in the main [`README`](../README.md#system-architecture); this page holds the design detail behind them. The methods explained in plain words, with the research behind each, are in [`methodology.md`](methodology.md).

Contents: [System diagram](#system-diagram) · [Two halves](#two-halves-of-the-system) · [Research pipeline](#research-pipeline) · [Targets](#targets) · [Features](#features) · [Ranking model v1.0](#ranking-model-v10) · [Evaluation rules](#evaluation-rules) · [Point-in-time rules](#point-in-time-rules-no-look-ahead) · [Price ranges](#price-ranges) · [Daily model](#daily-model-train-once-score-daily) · [Daily prices](#daily-prices) · [Server](#server) · [Dashboard](#dashboard) · [Failure handling](#failure-handling) · [Compute](#compute)

## System diagram

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/system_diagram_dark.png">
  <img alt="LatticeIQ system diagram: outside data feeds a research half (R1 download, R2 frozen data, R3 inputs, R4 walk-forward tests, R5 keep or drop, R6 train once, saved models) and a daily half on the AWS server (D1 update, D2 live data, D3 rank, D4 price ranges, D5 page data, D6 web server, D7 live track record), which serves the dashboard" src="assets/system_diagram_light.png" width="100%">
</picture>

<sub>Source: [`assets/diagram/system_diagram.html`](assets/diagram/system_diagram.html), rendered by `python docs/assets/diagram/render.py`. The same diagram as text follows, so it can be edited and diffed.</sub>

```mermaid
flowchart LR
    subgraph SRC["Outside data"]
        H["History: Tiingo + Yahoo prices,<br/>S&P 500 membership, SEC EDGAR,<br/>Alpaca 5-minute bars"]
        DF["Every day: Yahoo closes,<br/>Alpaca IEX real time, new 8-Ks"]
    end
    subgraph RES["Research half: PC, Kaggle, Colab"]
        R1["R1 Download and clean<br/>src/ingest/"]
        R2[("R2 Frozen research data<br/>data/clean/, config/universe.csv")]
        R3["R3 Inputs and target<br/>src/features/, src/targets.py"]
        R4["R4 Walk-forward tests<br/>scripts/run_experiment.py<br/>scripts/range_*_test.py"]
        R5["R5 Keep or drop<br/>results/, docs/decisions.md"]
        R6["R6 Train once<br/>scripts/train_final.py<br/>scripts/model_versions.py"]
    end
    M[("Saved models<br/>models/latticeiq_v1.npz = v1.2<br/>models/compare/ = v1.0")]
    subgraph DAY["Daily half: AWS Lightsail, after every close"]
        D1["D1 Update prices and filings<br/>src/ingest/live.py, alpaca_live.py"]
        D2[("D2 Live data<br/>data/live/")]
        D3["D3 Rank every stock<br/>scripts/score_today.py<br/>src/models/production.py"]
        D4["D4 Price ranges<br/>src/models/vol_ranges.py"]
        D5["D5 Build page data<br/>scripts/export_dashboard.py"]
        D6["D6 Web server<br/>scripts/run_dashboard.py, deploy/aws/"]
        D7[("D7 Forecast log and live record<br/>data/live/forecasts/<br/>src/models/live_record.py")]
    end
    UI["Dashboard<br/>app/"]
    H --> R1 --> R2 --> R3 --> R4 --> R5 --> R6 --> M
    DF --> D1 --> D2 --> D3 --> D5
    D2 --> D4 --> D5
    M -->|loads weights| D3
    R3 -.->|same feature code| D3
    R2 -.->|history spliced in memory| D3
    D5 <-->|log and score| D7
    D5 --> D6 <-->|pages and JSON| UI
```

| Step | What happens | Code |
|---|---|---|
| R1 | Download prices, filings and membership once; clean them | `src/ingest/`, `src/data/clean.py`, `scripts/build_universe.py`, `scripts/audit_universe.py` |
| R2 | Freeze them as "universe v2" so published results never change | `data/clean/*.parquet`, `config/universe.csv` |
| R3 | Build point-in-time inputs and the target | `src/features/`, `src/targets.py`, `build_panel` in `scripts/run_experiment.py` |
| R4 | Walk-forward test 2012–2024 with a 60-day gap; 2025–26 locked | `scripts/run_experiment.py`, `src/folds.py`, `src/eval/metrics.py`, `scripts/range_*_test.py` |
| R5 | Keep a change only under the rule written before the run | `results/<run>/`, [`results.md`](results.md), [`decisions.md`](decisions.md) |
| R6 | Train the chosen recipe on all data, check, promote | `scripts/train_final.py`, `scripts/kaggle_cloud.py final-model`, `scripts/model_versions.py` |
| D1–D2 | Fetch the newest closes and filings into `data/live/` | `src/ingest/live.py`, `src/ingest/alpaca_live.py`, `src/ingest/sec_events.py` |
| D3 | Rank every stock with every saved model; warnings and reasons | `scripts/score_today.py`, `src/models/production.py`, `flags.py`, `drivers.py` |
| D4 | Price ranges for 5, 20, 60 days | `src/models/vol_ranges.py` |
| D5 | Page data; log the day's forecasts | `scripts/export_dashboard.py` |
| D6 | Serve the site and the live-price API over HTTPS | `scripts/run_dashboard.py`, `deploy/aws/` |
| D7 | Score each logged forecast once its window ends | `src/models/live_record.py` |

## Two halves of the system

| | Research half | Daily half |
|---|---|---|
| Purpose | Decide which model and features work, and prove it | Serve the chosen model every day |
| Data | Frozen files in `data/clean/` ("universe v2", prices to 5 Nov 2026) | `data/live/`: three years of closing prices, replaced after every close |
| Runs | On Kaggle's GPU, started from the PC | On the PC, or on the AWS server ([`../deploy/aws/`](../deploy/aws/README.md)) |
| Models | Retrained inside every test year, never saved | `models/latticeiq_v1.npz` (v1.2, default) and `models/compare/` (v1.0), both ranked daily |
| Output | `results/<run>/` | `data/live/rank.json`, `app/data/*.json`, the dashboard |

The research data is frozen on purpose: updating it in place would change the data the published results were measured on. The daily half therefore keeps its own small price file and joins it to the research history only in memory, when scoring.

## Research pipeline

```mermaid
flowchart TD
    subgraph Ingest["1. Ingest  (src/ingest)"]
        T["tiingo.py, yahoo.py<br/>daily prices, adjusted"]
        E["edgar.py<br/>10-K / 10-Q values + filing dates"]
        V["sec_events.py<br/>8-K filings by event type"]
        F["fred.py<br/>macro with release dates (tested, not used)"]
        N["alpaca_news.py<br/>news (tested, not added)"]
    end
    subgraph Clean["2. Clean  (src/data, src/universe.py)"]
        C["align_to_calendar<br/>SPY trading days, fill gaps up to 5 days"]
        U["S&P 500 membership<br/>a stock is scored only while a member"]
    end
    subgraph Feat["3. Features  (src/features)"]
        P["price.py: 17"]
        FU["fundamentals.py: 15"]
        S["sector.py: 12"]
    end
    subgraph Model["4. Models  (src/models, scripts)"]
        RW["Random Walk baseline"]
        M["Neural net, 3 seeds = v1.0"]
        X["XGBoost, LightGBM, Ridge, ensembles<br/>compared, not chosen"]
        R["Range models<br/>vol_ranges.py, run_brackets.py"]
    end
    subgraph Eval["5. Evaluate  (src/eval/metrics.py)"]
        EV["hit rate, rank IC, Newey-West t,<br/>Diebold-Mariano vs Random Walk"]
        BR["range coverage and width"]
    end
    T --> C --> U --> P
    E --> FU
    P --> S
    FU --> S
    P --> M
    FU --> M
    S --> M
    P --> X
    FU --> X
    S --> X
    RW --> EV
    M --> EV
    X --> EV
    T --> R
    V --> R
    R --> BR
```

## Targets

`src/targets.py` builds, for each stock and date *t*:

- `y_h`: log return of the stock minus log return of SPY from the close of *t* to the close of *t + h* (h = 5, 20, 60 trading days)
- `beat_h`: 1 if `y_h > 0`
- `fret_h`: the stock's own future log return (used for price ranges)

Targets are clipped at the 1st and 99th percentile per date before training; metrics are always computed on the raw values.

## Features

44 inputs per stock per day. Each is turned into a rank across all stocks on that day (−0.5 to +0.5), which removes market-wide shifts. A missing value becomes 0, the middle rank.

| Group | Count | Names | Source |
|---|---|---|---|
| Price and volume | 17 | Returns over 5, 20, 60, 120, 252 days; 12-month momentum skipping the last month; return minus SPY over 20 and 60 days; volatility over 20 and 60 days and their ratio; distance from the 50- and 200-day average; unusual volume; RSI; beta and stock-specific volatility over 60 days | `src/features/price.py` |
| Fundamentals | 15 | Value: earnings, sales, free-cash-flow yield, book to market. Quality: return on equity, gross profitability, operating margin, accruals, leverage. Growth: revenue, assets. Earnings: unexpected earnings, days since the last filing, price reaction to the last filing. Size | `src/features/fundamentals.py` |
| Sector | 12 | Momentum of the stock's sector fund over 20 and 60 days; the stock's rank inside its sector on 10 of the features above | `src/features/sector.py` |

Sectors come from prices alone: each month-end a stock is assigned to the sector fund (XLK, XLF, XLE…) its returns followed most closely over the past year after removing the market move. No outside classification is needed and the label is known on that date.

Tested and not used: macro (8, `macro.py`), Kronos forecasts (2) and TimesFM forecasts (3) (`pretrained.py`). Tested and not added: news (8, `news.py`). Reasons and numbers: [`decisions.md`](decisions.md).

## Ranking model v1.0

| Item | Value |
|---|---|
| Type | Feed-forward neural net (PyTorch), `MLPSeeds` in `src/models/ensemble.py` |
| Shape | 44 inputs → 64 → 32 → 1 output, ReLU, dropout 0.1 |
| Training | Adam, learning rate 0.001, weight decay 0.00001, batches of 4,096, squared error on the standardised target, up to 8 passes; the latest 10% of training dates are held back and training stops when their error stops improving |
| Seeds | Three nets that differ only in their random start (42, 43, 44); the forecast is their average |
| Horizons | One model each for 5, 20 and 60 trading days |
| Trust factor *k* | `fit_shrunk` in `scripts/run_experiment.py`: a copy is trained on the first 80% of the training dates and checked on the rest (after a 60-day gap); *k* is the slope of real outcome on forecast, kept between 0 and 1. Final forecast = *k* × the forecast of a model trained on all training dates. With no skill, *k* goes to 0 and the forecast falls back to "no excess return" |
| Output | Expected excess return vs SPY per stock; stocks are ordered by it |

## Evaluation rules

| Rule | Where |
|---|---|
| Walk-forward: train on all years before the test year, test one calendar year, 2012 → 2024 | `src/folds.py` |
| 60-trading-day gap between the last training date and the first test date (at least the longest horizon, so no target overlaps) | `config/settings.yaml` |
| Every model is scored on the same weekly date grid (`eval_step: 5`) | `src/folds.py:eval_dates` |
| Holdout from 2025-01-01 is excluded everywhere; used once after the model was final ([`holdout-lock.md`](holdout-lock.md)) | `holdout_start` in settings |
| Rank IC t-statistics use Newey-West standard errors (targets overlap) | `src/eval/metrics.py` |
| Model vs Random Walk compared with Diebold-Mariano + HLN correction | `src/eval/metrics.py` |
| An add-on counts only if it beats v1.0 by clearly more than chance (two near-identical runs differ by 0.0005–0.0008 over 13 years and up to 0.015 in a single year), in most years, in the same Kaggle job | [`results.md`](results.md), section 0 |

## Point-in-time rules (no look-ahead)

| Data | Rule |
|---|---|
| Prices | Features on *t* use closes up to *t*; targets start at *t + 1* |
| Index membership | A stock is in the universe on *t* only if it was an S&P 500 member on *t* |
| Fundamentals (EDGAR) | First-filed value only (no restatements), usable from the day after the filing date, dropped after 450 days without a filing |
| Sectors | Assigned at the previous month-end from past prices only |
| 8-K events | Time-stamped by the SEC's acceptance time to the second |
| News | Articles at or after 4 pm New York count for the next trading day |
| Macro (FRED) | Each value usable only from its release date (ALFRED vintages); market series the next day |
| Kronos, TimesFM | Forecast made at *t* from data up to *t*, carried forward at most 31 days, never backwards |

Each rule has a test in `tests/test_pipeline.py` (64 tests). The two key sanity tests:

- **Random data → no skill.** On pure noise the model must show a rank IC t-statistic near 0. A "win" here means leakage.
- **Planted signal → found.** On data with a built-in momentum effect, the model must find it (t > 3).

## Price ranges

### Volatility range model (in the dashboard): `src/models/vol_ranges.py`

Version 2 since 17 Nov 2026 (tests in [`results.md`](results.md) section 5d).

1. **Volatility measures** per stock, each known at that day's close: based on each day's high-low range (Garman-Klass, last month), last week, 60-day, 250-day, and one weighted towards recent days. Version 1 used the plain average of four of them; it is still shown on the page as the stock's volatility.
2. **Volatility forecast** for the window: one least-squares regression of the log of the volatility that actually followed, on the logs of the five measures, the **market's mood** (SPY's last-month volatility against its last-year volatility, the same for every stock on a day), whether an earnings report is expected in the window, and the stock's **typical earnings move** (median |2-day move| around its last 8 reports) against its usual volatility. One regression per look-ahead.
3. **Range** for a look-ahead of *H* trading days: `low = price × exp(q_low × vol_forecast × √H)`, `high = price × exp(q_high × vol_forecast × √H)`.
4. **The multipliers** are not assumed from a bell curve: for each look-ahead and level (50%, 80%, 90%) `q_low` and `q_high` are the lower and upper quantiles of past outcomes divided by the forecast, so the range holds the price that share of the time on earlier windows. Up and down are fitted separately ("uneven"), because prices drift up; separately again for windows with an expected earnings report.
5. **The target day:** the likely middle (the median outcome), "the day's high stays below X" and "the day's low stays above Y", each fitted the same way to hold 9 times in 10 (the day's high and low reach beyond its close).
6. **Expected earnings date:** last year's earnings 8-K date plus 364 days (same weekday); it counts if it falls within 3 days of the window.
7. For the dashboard the weights and multipliers are fitted on windows that ended by 31 Dec 2024 and cached in `data/live/range_fit.json`. The 2012–2024 record refits them every year on earlier windows only.

**During the day** the page re-centres the range made at the last close on the price now and sizes it for the time left to the same end date: each side's distance from the price × √(days left ÷ *H*). This is not a separately tested model; the track record describes ranges made at the close.

### Quantile XGBoost + conformal calibration (first model, comparison pending): `scripts/run_brackets.py`

1. Scale each stock's future return by its recent volatility.
2. Quantile XGBoost predicts the 5 / 10 / 25 / 50 / 75 / 90 / 95% quantiles.
3. Conformal calibration on the previous years widens or narrows the ranges so that 80% ranges hold about 80% of the time.
4. Scored against a naive normal-volatility baseline: coverage, width, pinball loss.

The probability that a stock goes up, read off this model, lost to the plain historical rate and was removed.

## Daily model: train once, score daily

Code: `src/models/production.py`; commands `scripts/train_final.py` and `scripts/score_today.py`.

**Training** (`python -m scripts.kaggle_cloud final-model`, 6 minutes on a Kaggle GPU on 16 Nov 2026, about 8 GB of memory):

1. Build the same panel as the research code (price + fundamentals + sector features) on all research data.
2. For each horizon run the v1.0 recipe (`fit_shrunk`) on every date whose outcome is known.
3. Export the three nets per horizon as plain arrays and save them with a description: feature list, *k* and rows per horizon, last date learned from, creation time.
4. Check that the saved copy gives the same forecasts as the PyTorch model (difference below 0.0001; measured about 0.000000001).

**Scoring** (after every close, under a minute, no PyTorch):

1. Join each ticker's research price history to the daily prices at the last day both have (`splice`). The two sources adjust prices on different scales, so the adjusted price continues at the research scale; a split since the freeze (closes differ by more than 5% on the joining day) is recorded so market value stays right.
2. Build today's features with the research feature functions (`build_panel` with the joined prices), using every filing.
3. Take the latest day for which most members have a price, run the numpy forward pass, multiply by *k*.
4. Write `data/live/rank.json` (per stock and horizon: position, percentile, expected excess return) and add `data/live/forecasts/<day>.csv`.

Checked on the test data: research prices cut three weeks early and continued from a differently scaled daily file gave identical scores (difference 0.0).

Retraining monthly is enough; the server notices a new model file and ranks again. A retrained model never replaces the one in use directly: it waits in `models/candidates/` until `python -m scripts.model_versions promote` has checked it (same inputs, newer data, skill per horizon at most 0.01 below the model in use, sane outputs, and with `--today` a rank correlation of at least 0.5 with today's ranks). The old model is kept in `models/archive/`, every change is logged in `models/history.json`, and `rollback` restores the previous one (`src/models/versions.py`).

**Warnings** (`src/models/flags.py`, shown next to the rank): `rank.json` also stores each stock's share of empty inputs and days of prices; more than 25% empty or under 252 days marks the rank *low confidence*. A price whose last 20 days swung under 35% as much as its past year and under 12% a year is marked *pinned* (usually a pending cash takeover), with a note that the range is too narrow if the deal fails.

**Live track record** (`src/models/live_record.py`): `scripts/export_dashboard.py` writes the day's ranges to `data/live/range_log/<day>.csv` and scores every logged ranking and range whose window has ended into `track.json` (`live`). The daily model learns from 2025–26 as well, but that period is never used to test or choose anything: the holdout test trains its own model on data to 2024.

## Daily prices

`src/ingest/live.py` (closing prices, Yahoo Finance) and `src/ingest/alpaca_live.py` (prices during the day and the market clock, Alpaca).

| Rule | Detail |
|---|---|
| Which tickers | Current members, 15 market and sector funds, and former members that still traded at the freeze (the model's price features are ranks across all of them, as in training) |
| How much | Three years, replaced in full on every update, so splits and dividends stay consistent |
| When a day counts as finished | 16:20 New York time on a weekday; an unfinished day is never written to the file |
| When to download | When the file's last day is older than the last finished day; after a check that found nothing newer (a holiday), not again for 3 hours |
| Checking the newest day | Yahoo can serve a server a frozen mid-day bar as the finished day (found 18 Nov 2026: every close a late-morning price, off by up to 2%). Before saving, each stock's newest bar is compared with Alpaca's consolidated daily bar (all exchanges; free once 15 minutes old) and replaced if the close differs by more than 0.5% or the volume is under 80% of the day's. Without Alpaca keys the newest day is left out, and fetched again later, if the median stock traded under half its usual volume. A file saved before this check is checked once on the next start (`verify_last_day`, `recheck`) |
| Today so far | With Alpaca keys: IEX snapshots, up to 100 symbols a request, under 150 requests a minute (the free plan allows 200); the change is measured from our own last close and IEX volume is not shown. Otherwise, or if Alpaca fails: Yahoo, `quotes()`, delayed by up to 15 minutes. Only bars after the last finished day are returned |
| Market hours | With Alpaca keys: Alpaca's market clock (knows holidays and early closes), cached for a minute. Otherwise 9:30 to 16:00 New York, Monday to Friday, holidays not known |

## Server

`scripts/run_dashboard.py`: Python's standard `http.server` on `127.0.0.1:8600`, one background thread; the daily ranking runs in its own process (`scripts.score_today`, about 1.8 GB for a minute) so its memory is returned afterwards. On AWS it listens on `127.0.0.1` behind Caddy, which adds HTTPS. `LATTICEIQ_PASSWORD` in `.env` turns on a shared password (HTTP Basic); empty means open. Every response carries `X-Robots-Tag: noindex` and `/robots.txt` disallows crawling.

**On start:** update prices → update SEC filings (at most once in 20 hours) → rank with the saved model (only if prices or the model are newer than the last ranking) → rebuild the page data if any input is newer than it → start the background thread → open the browser. Each step is allowed to fail; the server then opens with the data on disk. `--no-update` skips all downloads.

**Background thread (every 10 seconds with IEX, every minute otherwise):**

- market open: fetch today's prices for all stocks, every 30 seconds from IEX or every 10 minutes from Yahoo;
- last finished day newer than the file (checked at most every 30 minutes): download it, rank again, rebuild the page data, clear the day's quotes.

**Endpoints:** `/api/today`, `/api/quote?t=`, `/api/analysts?t=` (see the README). `/api/quote` fetches one stock at most every 2 seconds from IEX, or every 20 seconds from Yahoo. `/api/today` includes the time the page data was built; when it changes, the page reloads. Responses are never cached.

## Dashboard

`app/`: plain HTML, CSS and JavaScript, no build step. TradingView Lightweight Charts 5.3 and the font are bundled in `app/vendor`.

| Part | Design |
|---|---|
| Pages | Overview, Stocks, Track record, switched by the address after `#` |
| Data | `app/data/index.json` (one row per stock) on load; `app/data/stocks/<T>.json` when a stock is opened; `track.json` for the track record |
| Live prices | Asks `/api/today` every 30 seconds and `/api/quote` for the open stock every 2–3 seconds (IEX) or 20 seconds (Yahoo); repaints the price (changed digits roll, green or red briefly), the ranges, the cone and the ladder |
| First load | Grey placeholders in the page's layout until the data arrives, then a short fade-in; on a stock switch only if loading takes over 0.15 s |
| Chart | Line or candles, volume, a custom cone drawing for the three ranges, marks for the period's high and low and for earnings days |
| Kept in the browser | Theme, starred stocks, filters, chart type, volume and past calls on or off (`localStorage`); nothing is sent anywhere |
| Logos | Loaded by the browser from an outside logo service by company web address; never stored in the project |
| Layout | One scrolling page with a fixed stock list and side panel on wide screens; single column on phones; light and dark themes |

Details of each card: [`../app/README.md`](../app/README.md).

## Failure handling

| What fails | What happens |
|---|---|
| No internet, or Yahoo / SEC not answering at start | A message is printed and the dashboard opens with the data on disk |
| Most tickers fail in a price update | The old price file is kept |
| A few tickers fail | They are listed; the rest is saved |
| The saved model is missing | Ranges and prices work; the rank panel says how to train the model |
| Ranking fails after a close | The page keeps its ranges; the error is printed and tried again later |
| Analyst data missing for a stock | Only that card says so; the last saved copy is used if there is one |
| A background update raises an error | It is printed and tried again a minute later; the server keeps running |

## Compute

Data downloads, daily scoring and the dashboard run on a laptop or a 1 GB server (with 2 GB of swap for the one-minute ranking). GPU jobs (training, walk-forward experiments, Kronos, TimesFM, sentiment scoring) run on Kaggle through `scripts/kaggle_cloud.py`: it uploads `data/clean/` as a private dataset, pushes the repo code as a notebook, waits, and downloads the output. See [`kaggle-workflow.md`](kaggle-workflow.md).

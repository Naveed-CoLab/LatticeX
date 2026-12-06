# scripts/: the commands

Everything you run is here, as `python -m scripts.<name>` from the repository root. The library code they call is mapped in [`../src/README.md`](../src/README.md).

## Daily: what the server runs (PC or AWS)

| Command | Does | Writes |
|---|---|---|
| `run_dashboard` | Starts the web server: updates prices and filings, ranks, builds page data, serves the site and `/api/today`, `/api/quote`, `/api/analysts`; repeats after every close | — |
| `score_today` | Ranks every stock with the saved models (run by the server in its own process) | `data/live/rank.json`, `data/live/forecasts/<day>.csv` |
| `export_dashboard` | Turns prices, ranges, ranks, filings and test results into the page's data; logs the day's ranges and scores the live record | `app/data/*.json`, `data/live/range_log/` |

On the server after a code change: `git pull && .venv/bin/python -m scripts.score_today && sudo systemctl restart latticeiq` (see [`../deploy/aws/README.md`](../deploy/aws/README.md)).

## Research: ranking model

| Command | Does |
|---|---|
| `run_experiment` | **The walk-forward test.** Builds the panel, trains any model and input set inside each test year 2012–2024, scores it. Flags: `--fundamentals --sectors` (v1.0), `--long-term --extra` (v1.2), `--horizon 5/20/60`, and the tested-and-dropped options (`--news`, `--insiders`, `--events`, `--tune`…) |
| `colab_run` | Runs a batch of `run_experiment` runs side by side on Colab and prints each against v1.0 |
| `kaggle_cloud` | Runs any heavy job on a Kaggle GPU from the PC: upload data, start, fetch results (`final-model`, `holdout`, `intraday-download`…) |
| `train_final` | Trains the daily model once on all data and saves it as plain arrays |
| `model_versions` | `promote` a retrained model after checks, `rollback` to the previous one |
| `shadow` | Compares a candidate model with the one in use on days neither was trained on |
| `rank_scores` | How each 1–10 score did in the walk-forward test (the record shown next to a score) |
| `breakdown` | Splits a run by size, sector, market mood and trend, or compares two runs group by group |

## Research: price ranges

| Command | Does | Result |
|---|---|---|
| `run_brackets` | First range model: quantile XGBoost + conformal calibration | Compared; v2 volatility model in use |
| `holdout_ranges` | The one-time 2025–26 test of the ranges (refuses a second run) | Passed, 18 Nov 2026 |
| `range_intraday_test` | Range model v2 vs v3 (plus intraday volatility from 5-minute bars) at 5, 20, 60 days | Keep v2, 5 Dec 2026 |
| `range_tomorrow_test` | The same question for tomorrow's range (1 day) | v3 passes, 5 Dec 2026 |
| `range_calibration_test` | Can the ranges hold 80% / 90% again: base, recent-years, adaptive calibration | Adaptive passes at 1, 5, 20 days; base kept at 60, 5 Dec 2026 |

Numbers for all of these: [`../docs/results.md`](../docs/results.md).

## Research: written, not yet measured on real data

| Command | Does |
|---|---|
| `run_crash_risk` | Chance a stock falls more than 10% within the next *h* days |
| `run_recovery` | After a sharp drop, how likely and how fast the price comes back |

## Data and setup

| Command | Does |
|---|---|
| `build_universe` | Builds `config/universe.csv`: who was in the S&P 500 on each day |
| `audit_universe` | Rejects price histories that belong to a different company |
| `check_keys` | Checks that the API keys in `.env` work |
| `kaggle_news` | Scores the news history with FinBERT on a Kaggle GPU (news was tested and not added) |
| `readme_shots` | Takes the README screenshots of the running site |

Data downloads themselves are modules in `src/ingest/`, for example `python -m src.ingest.edgar` or `python -m src.ingest.alpaca_intraday --probe`.

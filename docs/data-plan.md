# Data plan: more and better history, and tests that stay honest

_Written 2 Dec 2026. Decision: pay for survivorship-free data (CRSP through the university's WRDS, or Norgate) to train on more history, while still testing only on S&P 500 members._

## Why more data, and which

The ranking model learns from about 2.7 million stock-days (S&P 500 members since 2000, 722 stocks). The signal is small (rank IC about 0.02), so the model is limited by how many examples it sees and by the quality of its inputs, not by its size. Two changes give it more to learn from without touching how it is tested:

1. **Train broad, test narrow.** Learn from all US common stocks above a size floor (about 3,000 a day, including every company that later went bankrupt, was taken over or delisted), but score only S&P 500 members on each date, as now. Five to six times more training rows, same test.
2. **Longer and cleaner history.** Prices back to 1990 or earlier, keyed by a permanent security ID instead of the ticker (the ticker problem caused the 12 Nov data error), with delisting returns, so a stock that went to zero counts as a loss rather than vanishing.

## Sources

| Source | What it gives | Cost | Can the product use it? |
|---|---|---|---|
| **CRSP through WRDS** (if the university subscribes) | Daily prices, returns, shares outstanding and delisting returns for every US stock since 1926, keyed by PERMNO; with Compustat (quarterly accounts with report dates), IBES (analyst estimates and revisions), OptionMetrics (implied volatility), short interest | Free to students where the university subscribes | **No.** WRDS terms limit use to "academic and non-commercial research purposes only". Fine for the FYP and the report; a commercial launch needs another source, and weights trained on it should not be sold or published without reading the subscription agreement |
| **Norgate Data, Platinum** | US stocks including delisted ones from 1990, adjusted and unadjusted prices, index membership history | $346.50 for 6 months, $630 for 12 months (Diamond goes back to 1950) | Personal licence; check the terms before any commercial use. Python access runs on Windows only, which suits the project PC |
| Tiingo (current) | Prices for current and many delisted tickers, keyed by ticker | Free plan capped at 500 symbols a month | Research or personal use on the free plan |
| SEC EDGAR (current) | Fundamentals, 8-K events, Form 4 insiders, 13F holdings | Free | Yes, public data |

**Order:** ask the university first (an email to the business library or finance department: "Does the university subscribe to WRDS, and does the subscription include CRSP, Compustat, IBES and OptionMetrics? I need student access for my final-year project."). If WRDS has OptionMetrics and IBES, it also solves the two inputs we could not get for free: implied volatility and analyst estimates. If there is no WRDS, Norgate Platinum for 6 months covers prices.

## What gets built once the data is in

- `src/ingest/crsp.py` (or `norgate.py`): convert the export into our price format, keyed by the permanent ID, with delisting returns, and a membership table for the S&P 500 test set. Written once the export's exact columns are known.
- A training panel of all US common stocks above a size floor (price over $5 and in the top 3,000 by market value on the day); the test panel stays the S&P 500 members on each date.
- The same 13-year walk-forward with the 60-day gap, v1.0 retrained on the broad panel, compared with v1.0 on the narrow one using the paired rule. Nothing else changes in that run, so any gain is from the data.

## Tests that stay honest

The 2025–26 holdout was used once, for v1.0 and range model v2. It cannot be used again to choose anything. From now on:

1. **Walk-forward 2012–2024** for every candidate, with a breakdown by size, sector and market mood (`scripts/breakdown.py`, written into every run since 2 Dec 2026), so a gain that comes from one corner of the market is visible.
2. **A second untouched period, before 2012.** With CRSP or Norgate history back to 1990, the years 1995–2011 can be tested walk-forward for the first time (until now they were training years only). Nothing was ever chosen on them, so they are a second honest test. The rules are written before the run, as for the 2025–26 holdout.
3. **The live record.** Every published forecast since 16 Nov 2026 is scored once its window ends. A new version is put live only after it passes 1 (and 2 once the data exists); its live record then starts on the day it goes live and is reported separately.
4. **Adoption rule (unchanged):** paired date-by-date rank-IC gain with a Newey-West t of about 2 or more, better in most years, confirmed at 5 and 60 days.

## Adapting to the market without chasing noise

- **Monthly retraining** with checks and rollback (`scripts/model_versions.py`): every month the model learns the latest data.
- **Rolling window test** (`--window-years N`): train each fold on only its latest N years instead of all history. If 5 or 8 years beat all history in the walk-forward, the daily model switches to it; if not, more history is better and we keep it.
- **What each input is doing** (`factor_ic_by_year.csv` and `factor_ic_by_size.csv` in every run; Track record page): which inputs worked in which years and for which size of company, so a change in the market shows up in the numbers before anyone changes the model.
- **Why each stock is ranked where it is** (stock page): the families of inputs that pushed its rank up or down today.

Sources: [WRDS terms of use](https://wrds-www.wharton.upenn.edu/users/tou/), [Norgate stock market packages](https://norgatedata.com/stockmarketpackages.php).

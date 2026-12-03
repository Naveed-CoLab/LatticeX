"""What pushed a stock's rank up or down: the model's inputs grouped into families a person can read.

For each stock, a family's effect is measured by setting that family's inputs to 0, which is the middle of all
stocks on that day (every input is ranked across stocks), running the model again and taking the difference.
So "Trend over months +0.6" means: had this stock's trend been average, its score would have been 0.6 typical
spreads lower. It explains this model's forecast; it says nothing about whether the forecast will be right.
"""
import numpy as np

FAMILIES = {
    "Last month's move": ["ret_5", "ret_20", "xret_20", "rsi_14", "volume_z20", "news_sent_1d", "news_sent_5d",
                          "news_sent_20d", "news_cnt_5d", "news_cnt_20d", "news_abn_volume", "news_sent_surprise", "news_shock_3d",
                          "max_21"],
    "Trend over months and years": ["ret_60", "ret_120", "ret_252", "mom_12_1", "xret_60", "dist_ma50", "dist_ma200",
                                    "lt_ret_3y", "lt_ret_5y", "hi52", "resid_mom"],
    "How much it swings": ["vol_20", "vol_60", "vol_ratio", "beta_60", "idio_vol_60"],
    "Valuation": ["f_earnings_yield", "f_sales_yield", "f_book_to_market", "f_fcf_yield"],
    "Profitability and debt": ["f_roe", "f_gross_prof", "f_op_margin", "f_accruals", "f_leverage"],
    "Growth": ["f_rev_growth", "f_asset_growth"],
    "Latest earnings": ["f_sue", "f_days_since_filing", "f_filing_reaction"],
    "Company size": ["f_size"],
    "How easily it trades": ["amihud_21"],
    "Same month in past years": ["season"],
    "Sector and peers": ["sec_mom_20", "sec_mom_60", "ind_mom"],   # plus every sr_* (position inside its sector)
    "Insider trades": ["ins_buyers_90", "ins_buy_30", "ins_sell_90", "ins_net_90"],
    "Company filings (8-K)": [],                               # every ev_* input
}

LABELS = {
    "ret_5": "1-week return", "ret_20": "1-month return", "ret_60": "3-month return", "ret_120": "6-month return",
    "ret_252": "1-year return", "mom_12_1": "12-month momentum (skipping the last month)", "xret_20": "1-month return vs market",
    "xret_60": "3-month return vs market", "vol_20": "1-month volatility", "vol_60": "3-month volatility",
    "vol_ratio": "recent vs longer volatility", "dist_ma50": "distance from 50-day average", "dist_ma200": "distance from 200-day average",
    "volume_z20": "unusual trading volume", "rsi_14": "RSI (14 days)", "beta_60": "beta to the market", "idio_vol_60": "stock-specific volatility",
    "f_earnings_yield": "earnings yield", "f_sales_yield": "sales yield", "f_book_to_market": "book to market", "f_fcf_yield": "free cash flow yield",
    "f_roe": "return on equity", "f_gross_prof": "gross profitability", "f_op_margin": "operating margin", "f_accruals": "accruals",
    "f_leverage": "debt (leverage)", "f_rev_growth": "revenue growth", "f_asset_growth": "asset growth", "f_sue": "earnings surprise",
    "f_days_since_filing": "days since last report", "f_size": "company size", "f_filing_reaction": "price reaction to last report",
    "sec_mom_20": "sector's 1-month move", "sec_mom_60": "sector's 3-month move", "lt_ret_3y": "3-year trend", "lt_ret_5y": "5-year trend",
    "ins_buyers_90": "insiders buying (90 days)", "ins_buy_30": "insider purchases (30 days)", "ins_sell_90": "insider sales (90 days)",
    "ins_net_90": "insider net buying (90 days)",
    "hi52": "closeness to its 52-week high", "resid_mom": "1-year return the market does not explain",
    "max_21": "biggest one-day gain in the last month", "season": "its usual return in this calendar month",
    "amihud_21": "how much its price moves per dollar traded", "ind_mom": "its industry's 6-month move",
}


def label(f: str) -> str:
    if f.startswith("sr_"):
        return LABELS.get(f[3:], f[3:]) + " within its sector"
    return LABELS.get(f, f)


def family(f: str) -> str:
    if f.startswith("sr_"):
        return "Sector and peers"
    if f.startswith("ev_"):
        return "Company filings (8-K)"
    return next((k for k, v in FAMILIES.items() if f in v), "Other")


def contributions(forward, members, X: np.ndarray, feats: list) -> tuple:
    """-> (names, C) with C[i, j] = score of stock i minus its score with family j set to average,
    in units of the day's spread of scores (standard deviation across stocks)."""
    x = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
    base = forward(members, x)
    sd = float(np.std(base)) or 1.0
    fams = {}
    for j, f in enumerate(feats):
        fams.setdefault(family(f), []).append(j)
    names = list(fams)
    C = np.zeros((len(x), len(names)), dtype=np.float32)
    for k, n in enumerate(names):
        z = x.copy()
        z[:, fams[n]] = 0.0
        C[:, k] = (base - forward(members, z)) / sd
    return names, C


def top(names: list, row: np.ndarray, n: int = 3, floor: float = 0.05) -> list:
    """The n largest effects either way, [[family, effect], ...], biggest first; tiny ones left out."""
    order = np.argsort(-np.abs(row))
    return [[names[i], round(float(row[i]), 2)] for i in order[:n] if abs(row[i]) >= floor]

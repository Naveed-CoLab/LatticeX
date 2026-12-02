"""Two warnings the site shows next to a stock's rank and range, so a number is not trusted where it should not be.

  low_confidence(missing, days)   the model ranked the stock on too little: many of its inputs were empty (a
                                  spin-off with no accounts filed yet) or it has traded for under a year. Tests found
                                  ranks of stocks with short histories much less reliable (docs/results.md), so the
                                  site greys the rank and says why.
  pinned(adj)                     the price has nearly stopped moving: its last 20 days swing far less than its own
                                  past year. That is what a pending cash takeover does (the price sits just under the
                                  offer), and neither model knows about the deal: the range is then too narrow for
                                  the case that the deal fails, and the rank says nothing useful.

Both are plain rules on numbers the site already has; neither changes a forecast.
"""
import numpy as np

MISSING_MAX = 0.25        # more than a quarter of the inputs empty -> low confidence
MIN_DAYS = 252            # under one year of trading -> low confidence
QUIET_RATIO = 0.35        # last 20 days' swings under 35% of the past year's ...
QUIET_ABS = 0.12          # ... and under 12% a year in absolute terms -> pinned


def low_confidence(missing: float | None, days: int | None) -> dict | None:
    why = []
    if missing is not None and np.isfinite(missing) and missing > MISSING_MAX:
        why.append(f"{missing:.0%} of its inputs are empty")
    if days is not None and days < MIN_DAYS:
        why.append(f"it has traded for only {days} days")
    return {"why": why, "missing": None if missing is None else round(float(missing), 2), "days": days} if why else None


def pinned(adj: np.ndarray, short: int = 20, long: int = 252) -> dict | None:
    """adj: adjusted closes, oldest first. Volatility as the annualised standard deviation of daily log returns."""
    a = np.asarray(adj, dtype=float)
    a = a[np.isfinite(a) & (a > 0)]
    if len(a) < long // 2 + short:
        return None
    r = np.diff(np.log(a[-(long + 1):]))
    v_short, v_long = r[-short:].std(ddof=1) * np.sqrt(252), r[:-short].std(ddof=1) * np.sqrt(252)
    if not (v_long > 0) or not (v_short < QUIET_ABS and v_short < QUIET_RATIO * v_long):
        return None
    return {"vol20": round(float(v_short), 4), "vol_year": round(float(v_long), 4), "ratio": round(float(v_short / v_long), 3)}

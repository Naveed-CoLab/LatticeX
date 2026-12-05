"""Intraday volatility measures from 5-minute bars (src/ingest/alpaca_intraday.py), no network."""
import math

import numpy as np
import pandas as pd

from src.ingest.alpaca_intraday import daily_measures


def _bars(day: str, closes: list, open_: float, extra: bool = True) -> pd.DataFrame:
    """Regular-session bars from 9:30 New York time, plus a pre-market and an after-hours bar that must be ignored."""
    t0 = pd.Timestamp(f"{day} 09:30", tz="America/New_York")
    rows = [{"t": (t0 + pd.Timedelta(minutes=5 * i)).tz_convert("UTC").isoformat(), "o": open_ if i == 0 else closes[i - 1],
             "h": c * 1.001, "l": c * 0.999, "c": c, "v": 100} for i, c in enumerate(closes)]
    if extra:
        for hm, c in (("08:00", 50.0), ("16:00", 500.0), ("19:55", 5.0)):
            rows.append({"t": pd.Timestamp(f"{day} {hm}", tz="America/New_York").tz_convert("UTC").isoformat(),
                         "o": c, "h": c, "l": c, "c": c, "v": 1})
    return pd.DataFrame(rows)


def test_realized_variance_uses_only_the_regular_session_and_each_day_on_its_own():
    # one winter day (UTC-5) and one summer day (UTC-4): the session filter must follow New York time
    a = _bars("2024-01-10", [101.0, 100.0, 102.0], open_=100.0)
    b = _bars("2024-07-10", [200.0, 202.0], open_=201.0)
    d = daily_measures(pd.concat([a, b], ignore_index=True), "TEST").set_index("date")
    assert list(d.index) == [pd.Timestamp("2024-01-10"), pd.Timestamp("2024-07-10")]
    r1 = np.log([101 / 100, 100 / 101, 102 / 100])                   # first return from the open, then close to close
    r2 = np.log([200 / 201, 202 / 200])                               # the summer day starts again from its own open
    day1, day2 = d.loc["2024-01-10"], d.loc["2024-07-10"]
    assert day1["n"] == 3 and day2["n"] == 2                          # pre-market, 16:00 and after-hours bars ignored
    assert math.isclose(day1["rv"], float((r1 ** 2).sum()), rel_tol=1e-12)
    assert math.isclose(day2["rv"], float((r2 ** 2).sum()), rel_tol=1e-12)
    assert math.isclose(day1["rv_up"] + day1["rv_down"], day1["rv"], rel_tol=1e-12)
    assert math.isclose(day1["bv"], math.pi / 2 * (abs(r1[1] * r1[0]) + abs(r1[2] * r1[1])), rel_tol=1e-12)
    assert day1["open"] == 100.0 and day1["close"] == 102.0 and day1["volume"] == 300


def test_no_bars_gives_an_empty_table_with_the_columns():
    d = daily_measures(pd.DataFrame(columns=["t", "o", "h", "l", "c", "v"]), "NONE")
    assert d.empty and "rv" in d.columns

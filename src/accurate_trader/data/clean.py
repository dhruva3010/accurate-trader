"""Repair known problems in daily candles before a backtest reads them.

The stored files are never changed. Cleaning is applied when daily candles
are loaded, and every change is reported so it can be checked.

The problems below were all seen in Upstox daily history on 2 December 2026:

* Prices of zero (VEDL in 2005, MAZDOCK in 2018).
* Rows dated years before a stock was listed (360ONE, SBICARD), followed by
  a long gap.
* Days that trade entirely more than 50% above the whole of the day before,
  which mark a broken adjustment (CGPOWER on 2015-01-01, NMDC on 2022-10-27).
  A real surge is different: its low still overlaps the previous day's range.
  YESBANK rose 58% on 2020-03-17 and is left alone, as is its crash before.
* Old prices so small after adjustment that they move in a few coarse steps
  (BAJFINANCE before mid-2010 has ten distinct closes in two years).
* Demergers, which Upstox does not adjust for. The stock falls by the value
  of the business that left, and a holder did not lose that money.

The first four are handled by dropping the history before the problem, as if
the stock had been listed on that day. That only ever removes data. A
one-day *fall* is never treated this way, because real crashes happen and
hiding them would flatter a strategy. Falls are adjusted only for the
demergers listed in ``DEMERGERS``.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..models import MARKET_TZ

PRICE_COLUMNS = ["open", "high", "low", "close"]

#: A gap this long between two candles is treated as a fresh listing.
MAX_GAP_DAYS = 120
#: A day whose low is this far above the previous day's high is a data break.
MAX_DAILY_RISE = 0.50
#: Share of unchanged closes over a year above which prices are too coarse to use.
MAX_UNCHANGED_SHARE = 0.40
UNCHANGED_WINDOW = 252
#: One-day falls beyond this are listed by ``big_falls`` for a human to check.
BIG_FALL = 0.40

#: Ex-dates of demergers confirmed from public announcements. Prices before
#: each date are scaled by (close on the ex-date / previous close), so the fall
#: caused by the demerger disappears, and the ex-date candle is flattened to
#: its close. The close is used because the new price is only discovered
#: during that day: ADANIENT opened its ex-date at 573 against a previous close
#: of 637 and closed at 110. The cost is that the stock's own move on the
#: ex-date is treated as zero, a small error on one day.
DEMERGERS: dict[str, tuple[date, ...]] = {
    "ADANIENT": (date(2015, 6, 3),),   # ports, power and transmission businesses
    "CGPOWER": (date(2016, 3, 15),),   # consumer products business
    "SIEMENS": (date(2025, 4, 7),),    # energy business
    "TMPV": (date(2025, 10, 14),),     # Tata Motors commercial vehicles business
    "VEDL": (date(2026, 4, 30),),      # aluminium, oil and gas, power, iron and steel
}


def _adjust_demergers(symbol: str, frame: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    for ex_date in DEMERGERS.get(symbol, ()):
        stamp = pd.Timestamp(ex_date, tz=MARKET_TZ)
        before = frame.index < stamp
        on_day = frame.index.normalize() == stamp
        if not before.any() or not on_day.any():
            continue
        previous_close = float(frame.loc[before, "close"].iloc[-1])
        ex_close = float(frame.loc[on_day, "close"].iloc[0])
        factor = ex_close / previous_close
        if not 0.0 < factor < 1.0:
            continue
        frame = frame.copy()
        frame.loc[before, PRICE_COLUMNS] *= factor
        frame.loc[before, "volume"] /= factor
        frame.loc[on_day, PRICE_COLUMNS] = ex_close
        notes.append(
            f"scaled prices before {ex_date} by {factor:.4f} for the demerger on that date"
        )
    return frame


def _last_break(frame: pd.DataFrame) -> tuple[int, str]:
    """Position of the first row to keep, and why earlier rows are dropped."""
    keep_from, reason = 0, ""
    if len(frame) < 2:
        return keep_from, reason
    close = frame["close"].to_numpy()

    gaps = np.diff(frame.index.as_unit("ns").asi8) / 86_400e9  # in days
    wide = np.flatnonzero(gaps > MAX_GAP_DAYS)
    if len(wide):
        keep_from = int(wide[-1]) + 1
        reason = f"a gap of {int(gaps[wide[-1]])} days"

    low, high = frame["low"].to_numpy(), frame["high"].to_numpy()
    jumps = np.flatnonzero(low[1:] > (1.0 + MAX_DAILY_RISE) * high[:-1])
    if len(jumps) and int(jumps[-1]) + 1 > keep_from:
        i = int(jumps[-1])
        keep_from = i + 1
        reason = f"a jump of {100 * (close[i + 1] / close[i] - 1):.0f}% with no overlap between the two days"

    unchanged = pd.Series(np.diff(close) == 0.0)
    share = unchanged.rolling(UNCHANGED_WINDOW, min_periods=UNCHANGED_WINDOW // 2).mean()
    coarse = np.flatnonzero(share.to_numpy() > MAX_UNCHANGED_SHARE)
    if len(coarse) and int(coarse[-1]) + 2 > keep_from:
        keep_from = int(coarse[-1]) + 2
        reason = "prices too coarse to use (the close was unchanged on over 40% of days)"
    return keep_from, reason


def clean_daily(symbol: str, frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Cleaned daily candles for one symbol, and a note for each change made."""
    notes: list[str] = []
    if frame.empty:
        return frame, notes

    prices = frame[PRICE_COLUMNS]
    bad = ~((prices > 0).all(axis=1))
    if bad.any():
        frame = frame[~bad]
        notes.append(f"dropped {int(bad.sum())} rows with a zero or missing price")
    if frame.empty:
        return frame, notes

    frame = _adjust_demergers(symbol, frame, notes)

    keep_from, reason = _last_break(frame)
    if keep_from:
        first_kept = frame.index[keep_from].date() if keep_from < len(frame) else None
        frame = frame.iloc[keep_from:]
        notes.append(
            f"dropped {keep_from} rows before {first_kept} because of {reason}"
            if first_kept
            else f"dropped all {keep_from} rows because of {reason}"
        )
    return frame, notes


def big_falls(frame: pd.DataFrame) -> list[tuple[date, float, float]]:
    """One-day falls beyond 40%: (date, previous close, close). Each needs a human look."""
    close = frame["close"]
    change = close / close.shift(1) - 1.0
    return [
        (ts.date(), float(close.shift(1).loc[ts]), float(close.loc[ts]))
        for ts in change.index[change < -BIG_FALL]
    ]

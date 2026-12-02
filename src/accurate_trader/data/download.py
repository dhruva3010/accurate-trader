"""Fetch candles from a broker into the local store, skipping what is already there."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable

from ..brokers.base import Broker, BrokerError
from ..models import Interval
from .store import CandleStore


#: A stored close and a freshly fetched close for the same day may differ by this
#: much before the history is taken to have been re-adjusted by the broker.
READJUST_TOLERANCE = 0.001


@dataclass
class DownloadResult:
    saved: dict[str, int] = field(default_factory=dict)  # symbol -> rows now stored
    failed: dict[str, str] = field(default_factory=dict)  # symbol -> reason
    readjusted: list[str] = field(default_factory=list)  # symbols whose history was replaced


def missing_ranges(
    stored: tuple[date, date] | None, start: date, end: date
) -> list[tuple[date, date]]:
    """Date ranges to fetch so the store covers start..end.

    The last stored day is fetched again because it may have been saved
    while that session was still trading.
    """
    if start > end:
        return []
    if stored is None:
        return [(start, end)]
    first, last = stored
    ranges = []
    if start < first:
        ranges.append((start, min(end, first - timedelta(days=1))))
    if end >= last:
        ranges.append((max(start, last), end))
    return ranges


def download_candles(
    broker: Broker,
    store: CandleStore,
    symbols: list[str],
    interval: Interval,
    start: date,
    end: date,
    progress: Callable[[str, str], None] | None = None,
) -> DownloadResult:
    """Download candles for each symbol. One symbol failing does not stop the rest.

    A broker rewrites a stock's whole price history after a split or bonus. An
    update that only adds new days would then leave old prices on the old scale
    next to new prices on the new one, which looks like a crash. So each daily
    update also fetches the last finished day already stored and compares its
    close. When the two differ, the whole stored history is fetched again.
    """
    result = DownloadResult()
    for symbol in symbols:
        try:
            instrument = broker.instrument(symbol)
            stored = store.read(symbol, interval)
            rows = len(stored)
            coverage = (stored.index[0].date(), stored.index[-1].date()) if rows else None
            note = ""
            for lo, hi in missing_ranges(coverage, start, end):
                anchor = None
                if not interval.is_intraday and rows >= 2 and lo == max(start, coverage[1]):
                    anchor = stored.index[-2]
                    lo = min(lo, anchor.date())
                candles = broker.historical_candles(instrument, interval, lo, hi)
                if anchor is not None and anchor in candles.index:
                    old, new = float(stored.at[anchor, "close"]), float(candles.at[anchor, "close"])
                    if old > 0 and abs(new / old - 1.0) > READJUST_TOLERANCE:
                        candles = broker.historical_candles(instrument, interval, coverage[0], hi)
                        if not candles.empty:
                            rows = store.write(symbol, interval, candles, replace=True)
                            result.readjusted.append(symbol)
                            note = " (history was re-adjusted by the broker and has been replaced)"
                        continue
                if not candles.empty:
                    rows = store.write(symbol, interval, candles)
            result.saved[symbol] = rows
            if progress:
                progress(symbol, f"{rows} candles stored{note}")
        except BrokerError as exc:
            result.failed[symbol] = str(exc)
            if progress:
                progress(symbol, f"FAILED: {exc}")
    return result

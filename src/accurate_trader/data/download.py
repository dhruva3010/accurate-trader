"""Fetch candles from a broker into the local store, skipping what is already there."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable

from ..brokers.base import Broker, BrokerError
from ..models import Interval
from .store import CandleStore


@dataclass
class DownloadResult:
    saved: dict[str, int] = field(default_factory=dict)  # symbol -> rows now stored
    failed: dict[str, str] = field(default_factory=dict)  # symbol -> reason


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
    """Download candles for each symbol. One symbol failing does not stop the rest."""
    result = DownloadResult()
    for symbol in symbols:
        try:
            instrument = broker.instrument(symbol)
            rows = len(store.read(symbol, interval))
            for lo, hi in missing_ranges(store.coverage(symbol, interval), start, end):
                candles = broker.historical_candles(instrument, interval, lo, hi)
                if not candles.empty:
                    rows = store.write(symbol, interval, candles)
            result.saved[symbol] = rows
            if progress:
                progress(symbol, f"{rows} candles stored")
        except BrokerError as exc:
            result.failed[symbol] = str(exc)
            if progress:
                progress(symbol, f"FAILED: {exc}")
    return result

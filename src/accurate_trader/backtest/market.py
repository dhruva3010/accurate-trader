"""Candles held in memory for a backtest, as plain arrays for speed."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..models import MARKET_TZ, normalise_candles

IST_OFFSET_NS = 19_800 * 10**9  # +05:30
DAY_NS = 86_400 * 10**9


def day_number(ts_ns: int) -> int:
    """Count of local (IST) calendar days since the epoch."""
    return (ts_ns + IST_OFFSET_NS) // DAY_NS


def time_of_day_ns(ts_ns: int) -> int:
    """Nanoseconds since local (IST) midnight."""
    return (ts_ns + IST_OFFSET_NS) % DAY_NS


def to_timestamp(ts_ns: int) -> pd.Timestamp:
    return pd.Timestamp(ts_ns, unit="ns", tz="UTC").tz_convert(MARKET_TZ)


@dataclass(frozen=True)
class Bars:
    """One symbol's candles. ``ts`` is each bar's start time in UTC nanoseconds."""

    ts: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __len__(self) -> int:
        return len(self.ts)

    def upto(self, end: int, n: int | None = None) -> "Bars":
        """The bars before position ``end``, or only the last ``n`` of them."""
        start = 0 if n is None else max(0, end - n)
        return Bars(
            self.ts[start:end],
            self.open[start:end],
            self.high[start:end],
            self.low[start:end],
            self.close[start:end],
            self.volume[start:end],
        )

    def index_of(self, ts_ns: int) -> int:
        """Position of the bar starting exactly at ``ts_ns``, or -1."""
        i = int(np.searchsorted(self.ts, ts_ns))
        return i if i < len(self.ts) and self.ts[i] == ts_ns else -1

    def count_through(self, ts_ns: int) -> int:
        """How many bars start at or before ``ts_ns``."""
        return int(np.searchsorted(self.ts, ts_ns, side="right"))


class MarketData:
    """All symbols' candles for one backtest, on one shared timeline."""

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        if not frames:
            raise ValueError("A backtest needs candles for at least one symbol.")
        self.frames: dict[str, pd.DataFrame] = {}
        self._bars: dict[str, Bars] = {}
        for symbol, frame in frames.items():
            clean = normalise_candles(frame)
            if clean.empty:
                continue
            self.frames[symbol] = clean
            self._bars[symbol] = Bars(
                ts=clean.index.as_unit("ns").asi8.copy(),
                open=clean["open"].to_numpy(dtype="float64"),
                high=clean["high"].to_numpy(dtype="float64"),
                low=clean["low"].to_numpy(dtype="float64"),
                close=clean["close"].to_numpy(dtype="float64"),
                volume=clean["volume"].to_numpy(dtype="float64"),
            )
        if not self._bars:
            raise ValueError("Every symbol's candle frame was empty.")
        self.timeline: np.ndarray = np.unique(np.concatenate([b.ts for b in self._bars.values()]))

    @property
    def symbols(self) -> list[str]:
        return sorted(self._bars)

    def bars(self, symbol: str) -> Bars:
        return self._bars[symbol]

    def __contains__(self, symbol: str) -> bool:
        return symbol in self._bars

    def truncated(self, end: pd.Timestamp) -> "MarketData":
        """A copy holding only bars that start at or before ``end``."""
        cut = {s: f[f.index <= end] for s, f in self.frames.items()}
        return MarketData({s: f for s, f in cut.items() if not f.empty})

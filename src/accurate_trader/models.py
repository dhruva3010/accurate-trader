"""Shared value types: instruments, candle intervals and the candle frame layout."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

MARKET_TZ = "Asia/Kolkata"

#: Column order of every candle frame. The index is the bar's start time in MARKET_TZ.
CANDLE_COLUMNS = ["open", "high", "low", "close", "volume", "oi"]


@dataclass(frozen=True)
class Instrument:
    """A tradable instrument, or an index that is only quoted."""

    symbol: str
    key: str  # the broker's own identifier, e.g. "NSE_EQ|INE002A01018" on Upstox
    segment: str  # e.g. "NSE_EQ" or "NSE_INDEX"
    name: str = ""
    isin: str = ""
    tick_size: float = 0.05
    lot_size: int = 1

    @property
    def is_index(self) -> bool:
        return self.segment.endswith("_INDEX")


_UNITS = {"m": "minutes", "h": "hours", "d": "days", "w": "weeks", "M": "months"}
_INTERVAL_RE = re.compile(r"^(\d+)([mhdwM])$")


@dataclass(frozen=True)
class Interval:
    """A candle size such as 1m, 5m, 1h or 1d."""

    unit: str  # minutes | hours | days | weeks | months
    n: int = 1

    @classmethod
    def parse(cls, text: str) -> "Interval":
        match = _INTERVAL_RE.match(text.strip())
        if not match:
            raise ValueError(
                f"Unrecognised interval {text!r}. Use forms like 1m, 5m, 15m, 1h, 1d, 1w or 1M."
            )
        n, unit = int(match.group(1)), _UNITS[match.group(2)]
        if n < 1:
            raise ValueError("Interval length must be at least 1.")
        if unit in ("days", "weeks", "months") and n != 1:
            raise ValueError(f"Only single {unit} candles are supported.")
        return cls(unit, n)

    def __str__(self) -> str:
        short = {v: k for k, v in _UNITS.items()}[self.unit]
        return f"{self.n}{short}"

    @property
    def is_intraday(self) -> bool:
        return self.unit in ("minutes", "hours")


def empty_candles() -> pd.DataFrame:
    index = pd.DatetimeIndex([], tz=MARKET_TZ, name="ts")
    return pd.DataFrame(
        {c: pd.Series(dtype="float64") for c in CANDLE_COLUMNS}, index=index
    )


def normalise_candles(frame: pd.DataFrame) -> pd.DataFrame:
    """Return candles sorted by time, without duplicates, in the standard layout."""
    if frame.empty:
        return empty_candles()
    out = frame.copy()
    if out.index.tz is None:
        raise ValueError("Candle timestamps must carry a time zone.")
    out.index = out.index.tz_convert(MARKET_TZ)
    out.index.name = "ts"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out[CANDLE_COLUMNS].astype("float64")

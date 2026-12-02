"""Candles on disk, one Parquet file per broker, interval and symbol."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from ..models import MARKET_TZ, Interval, empty_candles, normalise_candles


class CandleStore:
    def __init__(self, root: Path | str, broker: str = "upstox") -> None:
        self.root = Path(root) / "candles" / broker

    def path(self, symbol: str, interval: Interval) -> Path:
        # Symbols such as "M&M" or "NIFTY 50" are valid file names; only "/" is not.
        return self.root / str(interval) / f"{symbol.replace('/', '_')}.parquet"

    def read(
        self,
        symbol: str,
        interval: Interval,
        start: date | None = None,
        end: date | None = None,
    ) -> pd.DataFrame:
        """Stored candles for ``symbol``, optionally limited to whole days start..end."""
        path = self.path(symbol, interval)
        if not path.exists():
            return empty_candles()
        frame = normalise_candles(pd.read_parquet(path))
        if start is not None:
            frame = frame[frame.index >= pd.Timestamp(start, tz=MARKET_TZ)]
        if end is not None:
            frame = frame[frame.index < pd.Timestamp(end, tz=MARKET_TZ) + pd.Timedelta(days=1)]
        return frame

    def write(
        self, symbol: str, interval: Interval, candles: pd.DataFrame, replace: bool = False
    ) -> int:
        """Merge ``candles`` into what is stored. New rows win on a clash. Returns total rows.

        With ``replace`` the stored candles are discarded first.
        """
        path = self.path(symbol, interval)
        merged = normalise_candles(candles)
        if not replace:
            merged = normalise_candles(pd.concat([self.read(symbol, interval), merged]))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp)
        tmp.replace(path)
        return len(merged)

    def coverage(self, symbol: str, interval: Interval) -> tuple[date, date] | None:
        """First and last stored trading dates, or None when nothing is stored."""
        frame = self.read(symbol, interval)
        if frame.empty:
            return None
        return frame.index[0].date(), frame.index[-1].date()

    def symbols(self, interval: Interval) -> list[str]:
        folder = self.root / str(interval)
        if not folder.exists():
            return []
        return sorted(p.stem for p in folder.glob("*.parquet"))

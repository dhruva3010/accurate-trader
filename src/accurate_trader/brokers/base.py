"""The interface every broker adapter implements.

Release 1 needs market data only. Live quotes and order placement will be
added to this interface in later steps, so the rest of the code never talks
to a broker's API directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import pandas as pd

from ..models import Instrument, Interval


class BrokerError(RuntimeError):
    """A broker request failed in a way a retry will not fix."""


class Broker(ABC):
    #: Short lowercase name, used in storage paths.
    name: str

    @abstractmethod
    def instruments(self) -> list[Instrument]:
        """All instruments this adapter can fetch data for."""

    @abstractmethod
    def historical_candles(
        self, instrument: Instrument, interval: Interval, start: date, end: date
    ) -> pd.DataFrame:
        """Candles from ``start`` to ``end`` inclusive, in the standard layout.

        The index is each bar's start time in the market time zone, sorted
        oldest first. See ``models.CANDLE_COLUMNS`` for the columns.
        """

    def instrument(self, symbol: str, segment: str | None = None) -> Instrument:
        """Look up one instrument by trading symbol (or by name for indices)."""
        wanted = symbol.strip().upper()
        matches = [
            i
            for i in self.instruments()
            if (i.symbol.upper() == wanted or i.name.upper() == wanted)
            and (segment is None or i.segment == segment)
        ]
        if not matches:
            raise BrokerError(f"No instrument named {symbol!r} on {self.name}.")
        # A stock and an index can share a symbol; prefer the tradable one.
        matches.sort(key=lambda i: i.is_index)
        return matches[0]

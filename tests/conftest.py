from __future__ import annotations

from typing import Callable

import pandas as pd
import pytest

from accurate_trader.backtest import Context
from accurate_trader.strategies import Strategy


def make_candles(rows, start="2025-01-06 09:15", freq="1min") -> pd.DataFrame:
    """Candles from (open, high, low, close) or (open, high, low, close, volume) rows."""
    index = pd.date_range(start, periods=len(rows), freq=freq, tz="Asia/Kolkata", name="ts")
    data = [tuple(r) + (1000,) * (5 - len(r)) + (0,) for r in rows]
    return pd.DataFrame(data, index=index, columns=["open", "high", "low", "close", "volume", "oi"])


class Scripted(Strategy):
    """Runs the given function on the given bar numbers (0 is the first bar)."""

    name = "scripted"

    def __init__(self, actions: dict[int, Callable[[Context], None]]) -> None:
        self.actions = actions
        self.bar = -1

    def on_bar(self, ctx: Context) -> None:
        self.bar += 1
        if self.bar in self.actions:
            self.actions[self.bar](ctx)


@pytest.fixture
def candles():
    return make_candles


@pytest.fixture
def scripted():
    return Scripted

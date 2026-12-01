"""Index trend filter.

Hold an index ETF while the index is above its long moving average, and hold
cash otherwise. By default the check happens on the first trading day of each
month against the 200-day average, which is close to Faber's 10-month rule.

The signal can come from the ETF's own price or from a separate symbol such
as the index itself. Cash earns nothing in this test, which understates the
strategy slightly compared with parking it in a liquid fund.

Run it on daily candles.
"""

from __future__ import annotations

import pandas as pd

from ..backtest.engine import Context
from ..backtest.market import MarketData
from ..costs import Product
from .base import Strategy
from .indicators import sma


class IndexTrend(Strategy):
    name = "index-trend"

    def __init__(
        self, average_days: int = 200, check: str = "monthly", signal_symbol: str | None = None
    ) -> None:
        if check not in ("monthly", "daily"):
            raise ValueError("check must be 'monthly' or 'daily'")
        self.average_days = average_days
        self.check = check
        self.signal_symbol = signal_symbol
        self._above: dict[str, pd.Series] = {}
        self._month: tuple[int, int] | None = None

    def prepare(self, data: MarketData) -> None:
        for symbol in data.symbols:
            if symbol == self.signal_symbol:
                continue
            source = data.frames[self.signal_symbol or symbol]["close"]
            average = sma(source, self.average_days)
            self._above[symbol] = (source > average).where(average.notna())

    def on_bar(self, ctx: Context) -> None:
        now = ctx.now
        if self.check == "monthly":
            month = (now.year, now.month)
            if month == self._month:
                return
            first_bar = self._month is None
            self._month = month
            if first_bar:
                return

        slot = 0.98 * ctx.equity / len(self._above)
        for symbol, above in self._above.items():
            state = above.get(now)
            if state is None or pd.isna(state) or ctx.open_orders(symbol):
                continue
            held = ctx.position(symbol, Product.DELIVERY)
            if state and held == 0:
                price = ctx.last_close(symbol)
                qty = int(slot // price) if price else 0
                if qty > 0:
                    ctx.buy(symbol, qty, Product.DELIVERY, tag="trend_up")
            elif not state and held > 0:
                ctx.close(symbol, Product.DELIVERY, tag="trend_down")

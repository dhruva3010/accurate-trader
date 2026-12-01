"""RSI(2) pullback.

Larry Connors' short-term mean reversion rules:

* Buy at the next open when a stock closes above its 200-day average (an
  uptrend), below its 5-day average (a pullback) and with 2-day RSI under 10.
* Sell at the next open after it closes back above its 5-day average.
* Hold a limited number of positions at equal weight. When there are more
  signals than free slots, the lowest RSI goes first.

Run it on daily candles.
"""

from __future__ import annotations

import numpy as np

from ..backtest.engine import Context
from ..backtest.market import MarketData
from ..costs import Product
from .base import Strategy
from .indicators import rsi, sma


class Rsi2Pullback(Strategy):
    name = "rsi2"

    def __init__(
        self,
        max_positions: int = 5,
        rsi_entry: float = 10.0,
        trend_days: int = 200,
        exit_days: int = 5,
        rsi_days: int = 2,
    ) -> None:
        self.max_positions = max_positions
        self.rsi_entry = rsi_entry
        self.trend_days = trend_days
        self.exit_days = exit_days
        self.rsi_days = rsi_days
        self._entries: dict[int, list[tuple[float, str]]] = {}
        self._exit_ok: dict[str, dict[int, bool]] = {}

    def prepare(self, data: MarketData) -> None:
        for symbol in data.symbols:
            close = data.frames[symbol]["close"]
            stamps = data.bars(symbol).ts
            short_avg = sma(close, self.exit_days)
            strength = rsi(close, self.rsi_days)
            enter = (
                (close > sma(close, self.trend_days))
                & (close < short_avg)
                & (strength < self.rsi_entry)
            ).to_numpy()
            for i in np.flatnonzero(enter):
                self._entries.setdefault(int(stamps[i]), []).append((float(strength.iloc[i]), symbol))
            leave = (close > short_avg).to_numpy()
            self._exit_ok[symbol] = {int(stamps[i]): True for i in np.flatnonzero(leave)}

    def on_bar(self, ctx: Context) -> None:
        now = ctx.now_ns
        held = [
            symbol
            for (symbol, product), qty in ctx.positions().items()
            if product is Product.DELIVERY and qty > 0 and symbol in self._exit_ok
        ]
        leaving = [s for s in held if self._exit_ok[s].get(now)]
        for symbol in leaving:
            if not ctx.open_orders(symbol):
                ctx.close(symbol, Product.DELIVERY, tag="rsi2_exit")

        candidates = self._entries.get(now)
        if not candidates:
            return
        waiting = sum(1 for o in ctx.open_orders() if o.tag == "rsi2_entry")
        free = self.max_positions - (len(held) - len(leaving)) - waiting
        if free <= 0:
            return
        slot = 0.98 * ctx.equity / self.max_positions
        for _, symbol in sorted(candidates)[:free]:
            if symbol in held or ctx.open_orders(symbol):
                continue
            price = ctx.last_close(symbol)
            qty = int(slot // price) if price else 0
            if qty > 0:
                ctx.buy(symbol, qty, Product.DELIVERY, tag="rsi2_entry")

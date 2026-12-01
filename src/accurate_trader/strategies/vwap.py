"""VWAP trend.

Rules follow Zarattini and Aziz (2023), "Volume Weighted Average Price
(VWAP): The Holy Grail for Day Trading Systems": be long while price is above
the session VWAP and short while it is below, flipping when a bar closes on
the other side, and hold nothing overnight.

The paper used 1-minute bars and about 15 trades a day. On Indian charges
that trade count is expensive, so this is meant for 5-minute bars or longer.
"""

from __future__ import annotations

import numpy as np

from ..backtest.engine import Context
from ..backtest.market import MarketData, time_of_day_ns
from ..costs import Product
from .base import Strategy
from .indicators import session_vwap


class VwapTrend(Strategy):
    name = "vwap-trend"

    def __init__(self, allow_short: bool = True, last_entry: str = "15:00") -> None:
        self.allow_short = allow_short
        hour, minute = (int(part) for part in last_entry.split(":"))
        self._last_entry_ns = (hour * 3600 + minute * 60) * 10**9
        self._side: dict[str, np.ndarray] = {}
        self._data: MarketData | None = None

    def prepare(self, data: MarketData) -> None:
        self._data = data
        for symbol in data.symbols:
            frame = data.frames[symbol]
            gap = (frame["close"] - session_vwap(frame)).to_numpy()
            # +1 above VWAP, -1 below, 0 when equal or when no volume has traded yet.
            self._side[symbol] = np.nan_to_num(np.sign(gap)).astype("int8")

    def on_bar(self, ctx: Context) -> None:
        if time_of_day_ns(ctx.now_ns) >= self._last_entry_ns:
            return  # the engine closes what is open at square-off time
        equity = ctx.equity
        budget = 0.98 * equity * ctx.config.intraday_leverage / len(self._side)
        for symbol, side in self._side.items():
            bars = self._data.bars(symbol)
            i = bars.index_of(ctx.now_ns)
            if i < 0 or ctx.open_orders(symbol):
                continue
            want = int(side[i])
            if want < 0 and not self.allow_short:
                want = 0
            held = ctx.position(symbol, Product.INTRADAY)
            if want == np.sign(held):
                continue
            target = want * int(budget // bars.close[i])
            change = target - held
            if change > 0:
                ctx.buy(symbol, change, Product.INTRADAY, tag="vwap_above")
            elif change < 0:
                ctx.sell(symbol, -change, Product.INTRADAY, tag="vwap_below")

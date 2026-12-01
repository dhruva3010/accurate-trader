"""Opening range breakout on stocks in play.

Rules follow Zarattini, Barbon and Aziz (2024), "A Profitable Day Trading
Strategy for the U.S. Equity Market", adapted to NSE hours:

* The opening range is the first 5 minutes (09:15 to 09:20 IST).
* If that range closed above its open, only a long is allowed, entered with a
  stop order at the range high. If it closed below, only a short at the low.
* The stop loss is 10% of the 14-day ATR away from the entry.
* Only the stocks with the highest opening relative volume are traded: the
  opening range's volume divided by its 14-day average, which must be at
  least 1.0.
* Each position risks 1% of equity, capped so all positions fit the account.
* Whatever is still open is closed by the engine at square-off time.

Run it on 1-minute candles.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..backtest.engine import Context, OrderType
from ..backtest.market import MarketData, day_number, time_of_day_ns
from ..costs import Product
from .base import Strategy
from .indicators import atr, daily_bars

MARKET_OPEN_MINUTE = 9 * 60 + 15
MINUTE_NS = 60 * 10**9


class OpeningRangeBreakout(Strategy):
    name = "orb"

    def __init__(
        self,
        top_n: int = 5,
        range_minutes: int = 5,
        min_relative_volume: float = 1.0,
        stop_atr_fraction: float = 0.10,
        risk_fraction: float = 0.01,
        atr_days: int = 14,
        volume_days: int = 14,
        min_price: float = 20.0,
        min_avg_volume: float = 100_000.0,
    ) -> None:
        self.top_n = top_n
        self.range_minutes = range_minutes
        self.min_relative_volume = min_relative_volume
        self.stop_atr_fraction = stop_atr_fraction
        self.risk_fraction = risk_fraction
        self.atr_days = atr_days
        self.volume_days = volume_days
        self.min_price = min_price
        self.min_avg_volume = min_avg_volume
        self._plan: dict[int, list[tuple[str, int, float, float]]] = {}
        self._signal_tod = 0
        self._done_day = -1

    def prepare(self, data: MarketData) -> None:
        bar_ns = int(np.diff(data.timeline).min()) if len(data.timeline) > 1 else MINUTE_NS
        range_end = MARKET_OPEN_MINUTE + self.range_minutes
        # Orders go in when the bar that completes the opening range has closed.
        self._signal_tod = range_end * MINUTE_NS - bar_ns

        tables = []
        for symbol in data.symbols:
            frame = data.frames[symbol]
            minute = frame.index.hour * 60 + frame.index.minute
            opening = frame[(minute >= MARKET_OPEN_MINUTE) & (minute < range_end)]
            if opening.empty:
                continue
            first = opening.groupby(opening.index.normalize()).agg(
                or_open=("open", "first"),
                or_high=("high", "max"),
                or_low=("low", "min"),
                or_close=("close", "last"),
                or_volume=("volume", "sum"),
            )
            daily = daily_bars(frame)
            # Everything below is shifted one day, so today sees only earlier days.
            first["atr"] = atr(daily["high"], daily["low"], daily["close"], self.atr_days).shift(1)
            first["avg_volume"] = daily["volume"].rolling(self.volume_days).mean().shift(1)
            usual = first["or_volume"].rolling(self.volume_days).mean().shift(1)
            first["relative_volume"] = first["or_volume"] / usual.where(usual > 0)
            first["symbol"] = symbol
            tables.append(first)
        if not tables:
            return

        every = pd.concat(tables)
        keep = (
            (every["relative_volume"] >= self.min_relative_volume)
            & (every["or_close"] != every["or_open"])
            & (every["atr"] > 0)
            & (every["or_open"] >= self.min_price)
            & (every["avg_volume"] >= self.min_avg_volume)
        )
        every = every[keep]
        for day, group in every.groupby(level=0):
            best = group.sort_values(["relative_volume", "symbol"], ascending=[False, True])
            picks = []
            for row in best.head(self.top_n).itertuples():
                long = row.or_close > row.or_open
                picks.append(
                    (
                        row.symbol,
                        1 if long else -1,
                        float(row.or_high if long else row.or_low),
                        float(self.stop_atr_fraction * row.atr),
                    )
                )
            self._plan[day_number(day.value)] = picks

    def on_bar(self, ctx: Context) -> None:
        day = day_number(ctx.now_ns)
        if day == self._done_day or time_of_day_ns(ctx.now_ns) < self._signal_tod:
            return
        self._done_day = day
        picks = self._plan.get(day)
        if not picks:
            return

        equity = ctx.equity
        # Keep 2% spare so slippage and charges do not push the last order over the limit.
        value_cap = 0.98 * equity * ctx.config.intraday_leverage / self.top_n
        for symbol, direction, entry, stop_distance in picks:
            qty = int(min(equity * self.risk_fraction / stop_distance, value_cap / entry))
            if qty <= 0:
                continue
            if direction > 0:
                ctx.buy(
                    symbol, qty, Product.INTRADAY, type=OrderType.STOP, price=entry,
                    stop_loss=entry - stop_distance, tag="orb_long",
                )
            else:
                ctx.sell(
                    symbol, qty, Product.INTRADAY, type=OrderType.STOP, price=entry,
                    stop_loss=entry + stop_distance, tag="orb_short",
                )

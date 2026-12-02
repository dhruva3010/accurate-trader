"""Momentum rotation.

Hold the stocks with the strongest volatility-adjusted 6-month and 12-month
returns, in the style of NSE's Nifty200 Momentum 30 index:

* Momentum ratio = price return over the window divided by the annualised
  volatility of daily returns over the past year.
* Each ratio is standardised across the universe, and the two are averaged.
* On the first trading day of a rebalance month, stocks that left the top N
  are sold and the new entrants are bought at equal weight.
* Optionally, new buys are paused while a market symbol is below its 200-day
  average.
* Optionally (``universe_size``), only the most traded stocks on each date are
  ranked. Give the strategy every stock you have data for and let this pick
  the list date by date, so that the test does not know today's index members.
* Optionally (``enter_on_start``), the first portfolio is bought on the first
  day the strategy runs instead of waiting for the next month to begin. A paper
  or live account opened mid-month uses this. Later rebalances stay monthly.

Run it on daily candles.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..backtest.engine import Context
from ..backtest.market import MarketData
from ..costs import Product
from .base import Strategy
from .indicators import cross_sectional_z, sma, top_by_turnover

YEAR, HALF_YEAR = 252, 126


class MomentumRotation(Strategy):
    name = "momentum"

    def __init__(
        self,
        top_n: int = 20,
        rebalance_months: int = 1,
        min_turnover: float = 5e7,
        market_filter: str | None = None,
        market_filter_days: int = 200,
        universe_size: int | None = None,
        enter_on_start: bool = False,
    ) -> None:
        self.top_n = top_n
        self.rebalance_months = rebalance_months
        self.min_turnover = min_turnover  # median daily traded value in rupees
        self.market_filter = market_filter
        self.market_filter_days = market_filter_days
        self.universe_size = universe_size  # rank only the N most traded stocks on each date
        self.enter_on_start = enter_on_start  # buy the first portfolio on the first bar
        self._score = pd.DataFrame()
        self._market_ok: pd.Series | None = None
        self._month: tuple[int, int] | None = None
        self._months_seen = 0

    def prepare(self, data: MarketData) -> None:
        universe = [s for s in data.symbols if s != self.market_filter]
        closes = pd.DataFrame({s: data.frames[s]["close"] for s in universe}).sort_index()
        volumes = pd.DataFrame({s: data.frames[s]["volume"] for s in universe}).sort_index()

        returns = np.log(closes).diff()
        volatility = returns.rolling(YEAR, min_periods=200).std() * math.sqrt(YEAR)
        volatility = volatility.where(volatility > 0)
        ratio_12 = (closes / closes.shift(YEAR) - 1.0) / volatility
        ratio_6 = (closes / closes.shift(HALF_YEAR) - 1.0) / volatility

        turnover = (closes * volumes).rolling(60, min_periods=40).median()
        liquid = turnover >= self.min_turnover
        if self.universe_size:
            liquid &= top_by_turnover(closes, volumes, self.universe_size)
        ratio_12, ratio_6 = ratio_12.where(liquid), ratio_6.where(liquid)
        self._score = (cross_sectional_z(ratio_12) + cross_sectional_z(ratio_6)) / 2.0

        if self.market_filter:
            market = data.frames[self.market_filter]["close"]
            self._market_ok = market > sma(market, self.market_filter_days)

    def on_bar(self, ctx: Context) -> None:
        now = ctx.now
        month = (now.year, now.month)
        if month == self._month:
            return
        first_bar = self._month is None
        self._month = month
        if first_bar:
            if not self.enter_on_start:
                return
        else:
            self._months_seen += 1
            if (self._months_seen - 1) % self.rebalance_months:
                return
        if now not in self._score.index:
            return

        ranked = self._score.loc[now].dropna().sort_values(ascending=False)
        target = list(ranked.index[: self.top_n])
        held = {
            symbol
            for (symbol, product), qty in ctx.positions().items()
            if product is Product.DELIVERY and qty > 0 and symbol in self._score.columns
        }
        for symbol in sorted(held - set(target)):
            ctx.close(symbol, Product.DELIVERY, tag="momentum_exit")

        if self._market_ok is not None and not bool(self._market_ok.get(now, False)):
            return  # market below its long average: no new buys

        buys = [s for s in target if s not in held and not ctx.open_orders(s)]
        if not buys:
            return
        equity = ctx.equity
        kept_value = sum(
            ctx.position(s, Product.DELIVERY) * (ctx.last_close(s) or 0.0)
            for s in held & set(target)
        )
        # Equal weight, but never more than the money the exits and spare cash provide.
        slot = 0.98 * min(equity / self.top_n, max(equity - kept_value, 0.0) / len(buys))
        for symbol in buys:
            price = ctx.last_close(symbol)
            qty = int(slot // price) if price else 0
            if qty > 0:
                ctx.buy(symbol, qty, Product.DELIVERY, tag="momentum_entry")

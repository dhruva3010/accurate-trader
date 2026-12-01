"""The strategy interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..backtest.engine import Context
    from ..backtest.market import MarketData


class Strategy(ABC):
    """A set of trading rules.

    ``on_bar`` runs after every bar closes. Orders it places can fill from the
    next bar onward. Read prices through ``ctx.history`` so only closed bars
    are visible.

    ``prepare`` runs once before the first bar and receives all the data, so
    that indicators can be computed in bulk. Anything computed there must use
    only past bars for each point in time: rolling windows are fine, and
    values meant for "today" should be shifted by one bar. The
    ``find_lookahead`` check catches mistakes here.
    """

    name = "strategy"

    def prepare(self, data: "MarketData") -> None:
        """Optional one-off setup before the first bar."""

    @abstractmethod
    def on_bar(self, ctx: "Context") -> None:
        """Decide what to do now that the current bar has closed."""

"""A deliberately simple strategy used to exercise the engine.

It is not one of the shortlisted strategies and there is no evidence that it
makes money after costs. It exists so the data layer, engine and report can
be run end to end.
"""

from __future__ import annotations

from ..backtest.engine import Context
from ..costs import Product
from .base import Strategy


class SmaCross(Strategy):
    """Hold a stock while its fast average is above its slow average.

    Capital is split equally across the symbols in the test.
    """

    name = "sma-cross"

    def __init__(self, fast: int = 20, slow: int = 50) -> None:
        if fast >= slow:
            raise ValueError("fast must be shorter than slow")
        self.fast, self.slow = fast, slow

    def on_bar(self, ctx: Context) -> None:
        slice_value = ctx.equity / len(ctx.symbols)
        for symbol in ctx.symbols:
            closes = ctx.history(symbol, self.slow).close
            if len(closes) < self.slow or ctx.open_orders(symbol):
                continue
            # Only act on symbols that traded on this bar.
            if ctx.history(symbol, 1).ts[-1] != ctx.now_ns:
                continue
            fast_above = closes[-self.fast :].mean() > closes.mean()
            held = ctx.position(symbol, Product.DELIVERY)
            if fast_above and held == 0:
                # Leave 1% spare so charges and an adverse open do not cause a rejection.
                qty = int(slice_value * 0.99 // closes[-1])
                if qty > 0:
                    ctx.buy(symbol, qty, Product.DELIVERY, tag="sma_cross_up")
            elif not fast_above and held > 0:
                ctx.close(symbol, Product.DELIVERY, tag="sma_cross_down")

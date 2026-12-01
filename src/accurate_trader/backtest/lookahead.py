"""A check that a strategy does not peek at future bars.

The strategy is run twice: once on all the data and once on data cut off at
some moment. Every order it placed up to the cut-off must be identical in
both runs. If one differs, the strategy used information from after the
cut-off, because that is the only thing the two runs did not share.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd

from .engine import BacktestResult, EngineConfig, run_backtest
from .market import MarketData, to_timestamp

_ORDER_KEYS = [
    "created_ts", "symbol", "side", "qty", "type", "price", "product", "tag",
    "stop_loss", "take_profit",
]


def _strategy_orders(result: BacktestResult, through: pd.Timestamp) -> pd.DataFrame:
    orders = result.orders
    orders = orders[(orders["origin"] == "strategy") & (orders["created_ts"] <= through)]
    return orders[_ORDER_KEYS].reset_index(drop=True)


def _same(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def find_lookahead(
    make_strategy: Callable[[], object],
    data: MarketData,
    cutoff: pd.Timestamp,
    config: EngineConfig | None = None,
) -> list[str]:
    """Return a description of each difference found. An empty list means a pass.

    ``make_strategy`` must build a fresh strategy each time it is called.
    One cut-off tests one moment, so run this at several cut-offs.
    """
    truncated = data.truncated(cutoff)
    last_bar = to_timestamp(int(truncated.timeline[-1]))
    full = _strategy_orders(run_backtest(data, make_strategy(), config), last_bar)
    cut = _strategy_orders(run_backtest(truncated, make_strategy(), config), last_bar)

    problems = []
    if len(full) != len(cut):
        problems.append(
            f"{len(full)} orders up to {last_bar} with all data, but {len(cut)} with data cut off there"
        )
    for i in range(min(len(full), len(cut))):
        a, b = full.iloc[i], cut.iloc[i]
        if not all(_same(a[k], b[k]) for k in _ORDER_KEYS):
            problems.append(f"order {i} differs: {a.to_dict()} vs {b.to_dict()}")
            break
    return problems

"""Backtesting: market data in memory, the engine, metrics and checks."""

from .engine import (
    Backtester,
    BacktestResult,
    Context,
    EngineConfig,
    Order,
    OrderStatus,
    OrderType,
    run_backtest,
)
from .lookahead import find_lookahead
from .market import Bars, MarketData
from .metrics import compute_metrics, format_metrics

__all__ = [
    "Backtester",
    "BacktestResult",
    "Bars",
    "Context",
    "EngineConfig",
    "MarketData",
    "Order",
    "OrderStatus",
    "OrderType",
    "compute_metrics",
    "find_lookahead",
    "format_metrics",
    "run_backtest",
]

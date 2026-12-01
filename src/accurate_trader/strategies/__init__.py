"""Trading strategies. Each one subclasses ``Strategy``."""

from .base import Strategy
from .examples import SmaCross
from .momentum import MomentumRotation
from .orb import OpeningRangeBreakout
from .rsi2 import Rsi2Pullback
from .trend import IndexTrend
from .vwap import VwapTrend

#: Strategies the command line can run, by name.
REGISTRY: dict[str, type[Strategy]] = {
    cls.name: cls
    for cls in (OpeningRangeBreakout, VwapTrend, MomentumRotation, Rsi2Pullback, IndexTrend, SmaCross)
}

__all__ = [
    "REGISTRY",
    "IndexTrend",
    "MomentumRotation",
    "OpeningRangeBreakout",
    "Rsi2Pullback",
    "SmaCross",
    "Strategy",
    "VwapTrend",
]

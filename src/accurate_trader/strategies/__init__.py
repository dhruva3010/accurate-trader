"""Trading strategies. Each one subclasses ``Strategy``."""

from .base import Strategy
from .examples import SmaCross

#: Strategies the command line can run, by name.
REGISTRY: dict[str, type[Strategy]] = {SmaCross.name: SmaCross}

__all__ = ["REGISTRY", "SmaCross", "Strategy"]

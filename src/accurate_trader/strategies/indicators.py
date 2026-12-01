"""Indicators. Every function uses only current and past rows for each output row."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(values: pd.Series, n: int) -> pd.Series:
    """Simple moving average over the last ``n`` rows, including the current one."""
    return values.rolling(n, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's relative strength index, from 0 to 100."""
    change = close.diff()
    gain = change.clip(lower=0.0)
    loss = -change.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    out = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    # No losses in the window means maximum strength, not an undefined value.
    return out.where(avg_loss > 0, 100.0).where(avg_gain.notna())


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """Average true range: the mean of the last ``n`` true ranges."""
    previous = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous).abs(), (low - previous).abs()], axis=1
    ).max(axis=1)
    return true_range.rolling(n, min_periods=n).mean()


def daily_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse intraday candles into one candle per trading day."""
    day = frame.index.normalize()
    return frame.groupby(day).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )


def session_vwap(frame: pd.DataFrame) -> pd.Series:
    """Volume-weighted average price since the start of each day, through each bar."""
    day = frame.index.normalize()
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    traded_value = (typical * frame["volume"]).groupby(day).cumsum()
    traded_volume = frame["volume"].groupby(day).cumsum()
    return (traded_value / traded_volume.where(traded_volume > 0)).astype("float64")


def cross_sectional_z(table: pd.DataFrame) -> pd.DataFrame:
    """Standardise each row: how far each column is from that row's mean, in deviations."""
    mean = table.mean(axis=1)
    spread = table.std(axis=1, ddof=0)
    return table.sub(mean, axis=0).div(spread.where(spread > 0, np.nan), axis=0)


def top_by_turnover(
    closes: pd.DataFrame, volumes: pd.DataFrame, n: int, days: int = 126
) -> pd.DataFrame:
    """True where a symbol is among the ``n`` most traded on that date.

    Traded value is the median of close times volume over the last ``days``
    rows, so each date's answer uses only that date and earlier ones. This
    gives a stock list that could have been known at the time, unlike a list
    of today's index members.
    """
    turnover = (closes * volumes).rolling(days, min_periods=days // 2).median()
    rank = turnover.rank(axis=1, ascending=False, method="first")
    return rank <= n

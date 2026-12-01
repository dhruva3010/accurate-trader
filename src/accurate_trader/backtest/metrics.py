"""Performance numbers computed from a finished backtest."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .engine import BacktestResult

TRADING_DAYS = 252
#: Below this many trades a result says little, and the report marks it so.
MIN_TRADES = 100


def daily_equity(equity: pd.Series) -> pd.Series:
    """Account value at the last bar of each trading day."""
    if equity.empty:
        return equity
    days = equity.index.normalize()
    return equity.groupby(days).last()


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough fall as a positive fraction, e.g. 0.25 for 25%."""
    if equity.empty:
        return 0.0
    peaks = equity.cummax()
    return float(((peaks - equity) / peaks).max())


def compute_metrics(
    result: "BacktestResult",
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> dict:
    """Metrics for the whole backtest, or for the part from ``start`` up to ``end``.

    A part starts from the account value just before it, and counts the
    trades that were entered inside it.
    """
    equity, exposure = result.equity, result.exposure
    trades, fills, rejections = result.trades, result.fills, result.rejections
    capital = result.config.capital
    if start is not None:
        before = equity[equity.index < start]
        capital = float(before.iloc[-1]) if len(before) else capital
        equity, exposure = equity[equity.index >= start], exposure[exposure.index >= start]
        trades = trades[trades["entry_ts"] >= start]
        fills = fills[fills["ts"] >= start]
        rejections = rejections[rejections["ts"] >= start]
    if end is not None:
        equity, exposure = equity[equity.index < end], exposure[exposure.index < end]
        trades = trades[trades["entry_ts"] < end]
        fills = fills[fills["ts"] < end]
        rejections = rejections[rejections["ts"] < end]

    daily = daily_equity(equity)
    out: dict = {"start_capital": capital}

    if daily.empty:
        return out
    final = float(daily.iloc[-1])
    out["end_capital"] = final
    out["total_return_pct"] = 100.0 * (final / capital - 1.0)

    years = max((daily.index[-1] - daily.index[0]).days, 1) / 365.25
    out["years"] = years
    out["cagr_pct"] = (
        100.0 * ((final / capital) ** (1.0 / years) - 1.0) if final > 0 else -100.0
    )

    # Returns per day, with the first day measured from starting capital.
    returns = daily.pct_change()
    returns.iloc[0] = daily.iloc[0] / capital - 1.0
    volatility = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    out["annual_volatility_pct"] = 100.0 * volatility * math.sqrt(TRADING_DAYS)
    # Sharpe ratio with a zero risk-free rate.
    out["sharpe"] = (
        float(returns.mean()) / volatility * math.sqrt(TRADING_DAYS) if volatility > 0 else 0.0
    )
    out["max_drawdown_pct"] = 100.0 * max_drawdown(
        pd.concat([pd.Series([capital]), equity.reset_index(drop=True)], ignore_index=True)
    )
    out["time_in_market_pct"] = 100.0 * float((exposure > 0).mean())

    n = len(trades)
    out["trades"] = n
    out["enough_trades"] = n >= MIN_TRADES
    out["total_costs"] = float(fills["charges"].sum()) if len(fills) else 0.0
    out["rejected_orders"] = len(rejections)
    if n == 0:
        return out

    net = trades["net_pnl"].to_numpy(dtype="float64")
    pct = trades["return_pct"].to_numpy(dtype="float64")
    wins, losses = net[net > 0], net[net <= 0]
    out["win_rate_pct"] = 100.0 * len(wins) / n
    out["avg_trade_pct"] = float(pct.mean())
    out["avg_win_pct"] = float(pct[net > 0].mean()) if len(wins) else 0.0
    out["avg_loss_pct"] = float(pct[net <= 0].mean()) if len(losses) else 0.0
    gross_loss = -float(losses.sum())
    out["profit_factor"] = float(wins.sum()) / gross_loss if gross_loss > 0 else float("inf")
    out["gross_pnl"] = float(trades["gross_pnl"].sum())
    out["net_pnl"] = float(net.sum())
    # t-statistic of the average trade return: how far it is from zero in standard errors.
    spread = float(np.std(pct, ddof=1)) if n > 1 else 0.0
    out["trade_t_stat"] = float(pct.mean()) / (spread / math.sqrt(n)) if spread > 0 else 0.0
    return out


_LAYOUT = [
    ("start_capital", "Start capital", "₹{:,.0f}"),
    ("end_capital", "End capital", "₹{:,.0f}"),
    ("total_return_pct", "Total return", "{:.2f}%"),
    ("cagr_pct", "Return per year (CAGR)", "{:.2f}%"),
    ("annual_volatility_pct", "Volatility per year", "{:.2f}%"),
    ("sharpe", "Sharpe ratio", "{:.2f}"),
    ("max_drawdown_pct", "Maximum drawdown", "{:.2f}%"),
    ("time_in_market_pct", "Time in market", "{:.1f}%"),
    ("trades", "Trades", "{:d}"),
    ("win_rate_pct", "Win rate", "{:.1f}%"),
    ("avg_trade_pct", "Average trade, net", "{:.3f}%"),
    ("avg_win_pct", "Average winner", "{:.3f}%"),
    ("avg_loss_pct", "Average loser", "{:.3f}%"),
    ("profit_factor", "Profit factor", "{:.2f}"),
    ("trade_t_stat", "Trade t-statistic", "{:.2f}"),
    ("gross_pnl", "Profit before costs", "₹{:,.0f}"),
    ("total_costs", "Costs paid", "₹{:,.0f}"),
    ("net_pnl", "Profit after costs", "₹{:,.0f}"),
    ("rejected_orders", "Rejected orders", "{:d}"),
]


def format_metrics(metrics: dict) -> str:
    """A plain-text table of the metrics, for the terminal."""
    lines = []
    for key, label, fmt in _LAYOUT:
        if key in metrics:
            lines.append(f"{label:<26}{fmt.format(metrics[key]):>16}")
    if metrics.get("trades", 0) and not metrics.get("enough_trades", True):
        lines.append(f"Note: fewer than {MIN_TRADES} trades, so treat this result as inconclusive.")
    return "\n".join(lines)

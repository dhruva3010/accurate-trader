"""Judge a strategy on data it was not tuned on, at normal and stressed slippage.

The strategy runs once over the whole period at each slippage setting. The
result is then split at a date: everything before it is "in sample" (the part
parameters may be tuned on) and everything from it on is "out of sample" (the
part that decides the verdict). Running once and splitting keeps indicator
warm-up intact across the boundary.

Verdict rules:

* FAIL when the account has lost more than half its starting capital before
  the split at stressed slippage. The run is one continuous account, so a
  strategy that loses its capital in sample has little left to trade with
  out of sample, and too few trades there must not read as "not enough data".
* INCONCLUSIVE when the out-of-sample part has fewer than 100 trades.
* FAIL when the out-of-sample part loses money at stressed slippage.
* PASS otherwise.

A pass means the strategy survived this test, not that it will make money.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from typing import Callable

import pandas as pd

from .backtest import EngineConfig, MarketData, run_backtest
from .backtest.metrics import MIN_TRADES, max_drawdown
from .costs import SlippageModel
from .models import MARKET_TZ
from .strategies.base import Strategy

PERIODS = ("in sample", "out of sample")
#: An in-sample loss beyond this share of starting capital fails the strategy outright.
WIPEOUT_LOSS_PCT = 50.0


@dataclass
class Evaluation:
    strategy: str
    params: dict
    split: pd.Timestamp
    first_bar: pd.Timestamp
    last_bar: pd.Timestamp
    symbols: list[str]
    capital: float
    rows: list[dict] = field(default_factory=list)  # one per slippage setting and period
    benchmark_label: str = ""
    benchmark: dict[str, dict] = field(default_factory=dict)  # period -> return and drawdown
    sensitivity: list[dict] = field(default_factory=list)
    verdict: str = ""
    reasons: list[str] = field(default_factory=list)
    data_notes: list[str] = field(default_factory=list)  # what cleaning changed


def _daily_closes(frame: pd.DataFrame) -> pd.Series:
    return frame["close"].groupby(frame.index.normalize()).last()


def buy_and_hold(frames: dict[str, pd.DataFrame]) -> pd.Series:
    """Value of one rupee held equally across the given symbols, rebalanced daily, no costs."""
    closes = pd.DataFrame({s: _daily_closes(f) for s, f in frames.items()}).sort_index()
    daily_return = (closes / closes.shift(1) - 1.0).mean(axis=1).fillna(0.0)
    return (1.0 + daily_return).cumprod()


def _curve_stats(curve: pd.Series) -> dict:
    if len(curve) < 2:
        return {}
    return {
        "total_return_pct": 100.0 * (float(curve.iloc[-1]) / float(curve.iloc[0]) - 1.0),
        "max_drawdown_pct": 100.0 * max_drawdown(curve),
    }


def evaluate(
    make_strategy: Callable[..., Strategy],
    frames: dict[str, pd.DataFrame],
    split: date,
    *,
    params: dict | None = None,
    config: EngineConfig | None = None,
    stress_bps: float = 10.0,
    benchmark: pd.DataFrame | None = None,
    benchmark_label: str = "",
    vary: dict[str, list] | None = None,
    data_notes: list[str] | None = None,
) -> Evaluation:
    params = dict(params or {})
    config = config or EngineConfig()
    data = MarketData(frames)
    cut = pd.Timestamp(split, tz=MARKET_TZ)
    index = pd.DatetimeIndex(data.timeline, tz="UTC").tz_convert(MARKET_TZ)
    if not (index[0] < cut <= index[-1]):
        raise ValueError(
            f"The split date {split} must fall inside the data, which runs from "
            f"{index[0].date()} to {index[-1].date()}."
        )

    out = Evaluation(
        strategy=getattr(make_strategy, "name", make_strategy.__name__),
        params=params,
        split=cut,
        first_bar=index[0],
        last_bar=index[-1],
        symbols=data.symbols,
        capital=config.capital,
        data_notes=list(data_notes or []),
    )

    def run(bps: float, overrides: dict | None = None):
        settings = replace(config, slippage=SlippageModel(bps=bps))
        return run_backtest(data, make_strategy(**{**params, **(overrides or {})}), settings)

    base_bps = config.slippage.bps
    by_setting = {}
    for label, bps in (("base", base_bps), ("stress", stress_bps)):
        result = run(bps)
        by_setting[label] = {
            "in sample": result.metrics(end=cut),
            "out of sample": result.metrics(start=cut),
        }
        for period in PERIODS:
            out.rows.append(
                {"slippage": label, "slippage_bps": bps, "period": period, **by_setting[label][period]}
            )

    curve = buy_and_hold({"benchmark": benchmark} if benchmark is not None else frames)
    out.benchmark_label = benchmark_label or (
        "Buy and hold benchmark" if benchmark is not None
        else "Buy and hold of the tested symbols, equal weight"
    )
    out.benchmark = {
        "in sample": _curve_stats(curve[curve.index < cut]),
        "out of sample": _curve_stats(curve[curve.index >= cut.normalize()]),
    }

    for key, values in (vary or {}).items():
        for value in values:
            result = run(base_bps, {key: value})
            oos = result.metrics(start=cut)
            ins = result.metrics(end=cut)
            out.sensitivity.append(
                {
                    "param": key,
                    "value": value,
                    "in_sample_return_pct": ins.get("total_return_pct"),
                    "out_of_sample_return_pct": oos.get("total_return_pct"),
                    "out_of_sample_sharpe": oos.get("sharpe"),
                    "out_of_sample_trades": oos.get("trades", 0),
                }
            )

    _decide(out, by_setting)
    return out


def _decide(out: Evaluation, by_setting: dict) -> None:
    stress = by_setting["stress"]["out of sample"]
    base_in = by_setting["base"]["in sample"]
    trades = stress.get("trades", 0)
    result = stress.get("total_return_pct", 0.0)
    reasons = []
    lost_before = -by_setting["stress"]["in sample"].get("total_return_pct", 0.0)

    if lost_before > WIPEOUT_LOSS_PCT:
        out.verdict = "FAIL"
        reasons.append(
            f"Lost {lost_before:.2f}% of the starting capital in sample at stressed slippage, "
            f"leaving little to trade with out of sample ({trades} trades there)."
        )
    elif trades < MIN_TRADES:
        out.verdict = "INCONCLUSIVE"
        reasons.append(
            f"Only {trades} trades out of sample; at least {MIN_TRADES} are needed to judge."
        )
    elif result <= 0:
        out.verdict = "FAIL"
        reasons.append(f"Lost {abs(result):.2f}% out of sample at stressed slippage.")
    else:
        out.verdict = "PASS"
        reasons.append(f"Made {result:.2f}% out of sample at stressed slippage, after all costs.")

    if base_in.get("total_return_pct", 0.0) > 0 >= by_setting["base"]["out of sample"].get(
        "total_return_pct", 0.0
    ):
        reasons.append("Profitable in sample but not out of sample, a sign of overfitting.")
    held = out.benchmark.get("out of sample", {})
    if held:
        gap = result - held["total_return_pct"]
        word = "beat" if gap > 0 else "lagged"
        reasons.append(
            f"Out of sample it {word} buy and hold by {abs(gap):.2f} percentage points, with a "
            f"maximum drawdown of {stress.get('max_drawdown_pct', 0.0):.2f}% against "
            f"{held['max_drawdown_pct']:.2f}%."
        )
    out.reasons = reasons


def _cell(row: dict, key: str, fmt: str) -> str:
    value = row.get(key)
    return "" if value is None else fmt.format(value)


def to_markdown(ev: Evaluation) -> str:
    """The evaluation as a Markdown report."""
    params = ", ".join(f"{k}={v}" for k, v in ev.params.items()) or "defaults"
    lines = [
        f"# Evaluation: {ev.strategy}",
        "",
        f"**Verdict: {ev.verdict}.** " + " ".join(ev.reasons),
        "",
        f"- Data: {ev.first_bar.date()} to {ev.last_bar.date()}, {len(ev.symbols)} symbols",
        f"- In sample: before {ev.split.date()}. Out of sample: from {ev.split.date()}",
        f"- Starting capital: ₹{ev.capital:,.0f}",
        f"- Parameters: {params}",
        "",
        "## Results after all costs",
        "",
        "| Slippage | Period | Return | Per year | Max drawdown | Sharpe | Trades | Win rate | Avg trade | Costs paid |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in ev.rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{row['slippage']} ({row['slippage_bps']:g} bps)",
                    row["period"],
                    _cell(row, "total_return_pct", "{:.2f}%"),
                    _cell(row, "cagr_pct", "{:.2f}%"),
                    _cell(row, "max_drawdown_pct", "{:.2f}%"),
                    _cell(row, "sharpe", "{:.2f}"),
                    _cell(row, "trades", "{:d}"),
                    _cell(row, "win_rate_pct", "{:.1f}%"),
                    _cell(row, "avg_trade_pct", "{:.3f}%"),
                    _cell(row, "total_costs", "₹{:,.0f}"),
                ]
            )
            + " |"
        )
    lines += ["", f"## {ev.benchmark_label}", "", "| Period | Return | Max drawdown |", "| --- | --- | --- |"]
    for period in PERIODS:
        stats = ev.benchmark.get(period, {})
        lines.append(
            f"| {period} | {_cell(stats, 'total_return_pct', '{:.2f}%')} "
            f"| {_cell(stats, 'max_drawdown_pct', '{:.2f}%')} |"
        )
    lines += ["", "The benchmark pays no costs, so it is slightly flattered."]

    if ev.sensitivity:
        lines += [
            "",
            "## Nearby parameter values",
            "",
            "A robust strategy gives similar results for neighbouring values.",
            "",
            "| Parameter | Value | In-sample return | Out-of-sample return | Out-of-sample Sharpe | Out-of-sample trades |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for row in ev.sensitivity:
            lines.append(
                f"| {row['param']} | {row['value']} | {_cell(row, 'in_sample_return_pct', '{:.2f}%')} "
                f"| {_cell(row, 'out_of_sample_return_pct', '{:.2f}%')} "
                f"| {_cell(row, 'out_of_sample_sharpe', '{:.2f}')} | {row['out_of_sample_trades']} |"
            )

    if ev.data_notes:
        shown = ev.data_notes[:15]
        lines += ["", "## Data cleaning applied", ""] + [f"- {note}" for note in shown]
        if len(ev.data_notes) > len(shown):
            lines.append(f"- and {len(ev.data_notes) - len(shown)} more (run `at check-data`)")

    lines += [
        "",
        "## Read this before trusting the numbers",
        "",
        "- The data holds only stocks that are listed today. Delisted stocks are missing, and a "
        "symbol list taken from today's index also leaves out the ones it dropped. Both make past "
        "results look better than they were.",
        "- Slippage is an assumption until paper trading measures it.",
        "- Prices are adjusted for splits and bonuses. A share that cost more than one slot of the "
        "account at the time can look affordable in the test, so a small account could not have "
        "bought every stock the test did.",
        "- Results are before tax.",
        "",
    ]
    return "\n".join(lines)

import json
import os
import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

from accurate_trader.backtest import EngineConfig
from accurate_trader.backtest.engine import Context
from accurate_trader.cli import main
from accurate_trader.costs import Product
from accurate_trader.data import CandleStore
from accurate_trader.evaluate import buy_and_hold, evaluate, to_markdown
from accurate_trader.models import Interval
from accurate_trader.strategies import SmaCross, Strategy


def daily_frame(closes, start="2022-01-03"):
    closes = np.asarray(closes, dtype="float64")
    index = pd.bdate_range(start, periods=len(closes), tz="Asia/Kolkata", name="ts")
    return pd.DataFrame(
        {"open": closes, "high": closes * 1.01, "low": closes * 0.99, "close": closes,
         "volume": 1e6, "oi": 0.0},
        index=index,
    )


def noisy(days=700, drift=0.0005, seed=1):
    rng = np.random.default_rng(seed)
    return daily_frame(100 * np.exp(np.cumsum(rng.normal(drift, 0.015, days))))


class Churn(Strategy):
    """Buys and sells every other day: many trades, no edge, so costs sink it."""

    name = "churn"

    def __init__(self, qty: int = 100) -> None:
        self.qty, self.bar = qty, 0

    def on_bar(self, ctx: Context) -> None:
        self.bar += 1
        if ctx.position("X", Product.DELIVERY):
            ctx.close("X", Product.DELIVERY)
        elif self.bar % 2:
            ctx.buy("X", self.qty, Product.DELIVERY)


class AlwaysWins(Strategy):
    """Holds a steadily rising stock for a day at a time."""

    name = "always-wins"

    def on_bar(self, ctx: Context) -> None:
        if ctx.position("X", Product.DELIVERY):
            ctx.close("X", Product.DELIVERY)
        else:
            ctx.buy("X", int(0.5 * ctx.equity // ctx.last_close("X")), Product.DELIVERY)


FLAT = daily_frame(np.full(700, 100.0))
RISING = daily_frame(100 * 1.01 ** np.arange(700))
SPLIT = date(2023, 6, 1)


def test_a_strategy_with_no_edge_fails_once_costs_are_counted():
    ev = evaluate(Churn, {"X": FLAT}, SPLIT)
    assert ev.verdict == "FAIL"
    oos = [r for r in ev.rows if r["period"] == "out of sample"]
    assert all(r["total_return_pct"] < 0 and r["trades"] >= 100 for r in oos)
    # Stressed slippage must hurt more than base slippage.
    assert oos[1]["total_return_pct"] < oos[0]["total_return_pct"]


def test_a_strategy_that_survives_stressed_costs_passes():
    ev = evaluate(AlwaysWins, {"X": RISING}, SPLIT)
    assert ev.verdict == "PASS"
    assert "after all costs" in ev.reasons[0]


def test_too_few_trades_is_inconclusive_whatever_the_profit():
    ev = evaluate(SmaCross, {"X": noisy()}, SPLIT)
    assert ev.verdict == "INCONCLUSIVE"
    assert "at least 100" in ev.reasons[0]


class BurnsOut(Strategy):
    """Holds a falling stock with everything it has, then stops before the split."""

    name = "burns-out"

    def __init__(self) -> None:
        self.bar = 0

    def on_bar(self, ctx: Context) -> None:
        self.bar += 1
        if self.bar > 250:
            return
        if ctx.position("X", Product.DELIVERY):
            ctx.close("X", Product.DELIVERY)
        else:
            ctx.buy("X", int(0.95 * ctx.equity // ctx.last_close("X")), Product.DELIVERY)


def test_losing_most_of_the_capital_before_the_split_fails_rather_than_being_inconclusive():
    falling = daily_frame(100 * 0.99 ** np.arange(700))
    ev = evaluate(BurnsOut, {"X": falling}, SPLIT, config=EngineConfig(capital=1_000_000))
    out_of_sample = next(r for r in ev.rows if r["slippage"] == "stress" and r["period"] == "out of sample")
    assert out_of_sample["trades"] == 0  # this alone used to read as "not enough data"
    assert ev.verdict == "FAIL"
    assert "of the starting capital in sample" in ev.reasons[0]


def test_in_and_out_of_sample_parts_cover_the_whole_run_once():
    ev = evaluate(Churn, {"X": FLAT}, SPLIT)
    base = {r["period"]: r for r in ev.rows if r["slippage"] == "base"}
    # Out of sample starts from the account value in sample ended with.
    assert base["out of sample"]["start_capital"] == pytest.approx(base["in sample"]["end_capital"])
    total = EngineConfig().capital + sum(
        r["end_capital"] - r["start_capital"] for r in base.values()
    )
    assert total == pytest.approx(base["out of sample"]["end_capital"])


def test_benchmark_is_buy_and_hold_split_at_the_same_date():
    frames = {"X": RISING, "Y": FLAT}
    curve = buy_and_hold(frames)
    assert curve.iloc[1] == pytest.approx(1.005)  # average of +1% and 0%
    ev = evaluate(Churn, {"X": FLAT}, SPLIT, benchmark=RISING, benchmark_label="Buy and hold UP")
    assert ev.benchmark["out of sample"]["total_return_pct"] > 100
    assert ev.benchmark["out of sample"]["max_drawdown_pct"] == pytest.approx(0.0)
    assert any("lagged buy and hold" in reason for reason in ev.reasons)


def test_nearby_parameter_values_are_reported():
    ev = evaluate(Churn, {"X": FLAT}, SPLIT, vary={"qty": [50, 100, 200]})
    assert [row["value"] for row in ev.sensitivity] == [50, 100, 200]
    text = to_markdown(ev)
    assert "## Nearby parameter values" in text and "**Verdict: FAIL.**" in text


def test_split_must_fall_inside_the_data():
    with pytest.raises(ValueError, match="must fall inside the data"):
        evaluate(Churn, {"X": FLAT}, date(2030, 1, 1))


def test_command_line_evaluate_writes_a_report(tmp_path, monkeypatch, capsys):
    data_dir = tmp_path / "data"
    store = CandleStore(data_dir)
    store.write("TCS", Interval.parse("1d"), noisy(seed=2))
    store.write("NIFTYBEES", Interval.parse("1d"), noisy(seed=3))
    monkeypatch.setenv("AT_DATA_DIR", str(data_dir))
    monkeypatch.chdir(tmp_path)

    out = tmp_path / "runs" / "sma"
    code = main([
        "evaluate", "--strategy", "sma-cross", "--symbols", "TCS", "--split", "2023-06-01",
        "--param", "fast=10", "--param", "slow=30", "--vary", "fast=5,10,15",
        "--benchmark", "NIFTYBEES", "--out", str(out),
    ])
    assert code == 0
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Parameters: fast=10, slow=30" in report
    assert "## Buy and hold NIFTYBEES" in report
    saved = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
    assert saved["verdict"] in ("PASS", "FAIL", "INCONCLUSIVE")
    assert len(saved["sensitivity"]) == 3


def test_command_line_rejects_unknown_strategy_settings(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    CandleStore(data_dir).write("TCS", Interval.parse("1d"), noisy())
    monkeypatch.setenv("AT_DATA_DIR", str(data_dir))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="Bad --param"):
        main(["backtest", "--strategy", "sma-cross", "--symbols", "TCS", "--param", "nope=1"])


def test_reports_survive_a_legacy_code_page(tmp_path):
    """On Windows a piped program gets a code page with no rupee sign. Nothing may crash."""
    data_dir = tmp_path / "data"
    CandleStore(data_dir).write("TCS", Interval.parse("1d"), noisy(seed=2))
    symbols = tmp_path / "list.txt"
    symbols.write_bytes(b"\xef\xbb\xbfTCS\r\n")  # as Notepad saves it, with a byte order mark
    out = tmp_path / "runs" / "sma"
    env = {
        **os.environ,
        "AT_DATA_DIR": str(data_dir),
        # Make the default text encoding ASCII and the terminal encoding cp1252.
        "LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252",
    }
    done = subprocess.run(
        [sys.executable, "-m", "accurate_trader.cli", "evaluate", "--strategy", "sma-cross",
         "--symbols-file", str(symbols), "--split", "2023-06-01", "--out", str(out)],
        cwd=tmp_path, env=env, capture_output=True,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert "₹" in done.stdout.decode("utf-8")
    assert "₹" in (out / "report.md").read_text(encoding="utf-8")

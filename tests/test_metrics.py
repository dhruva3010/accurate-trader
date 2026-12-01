import json

import numpy as np
import pandas as pd
import pytest

from accurate_trader.backtest import EngineConfig, MarketData, format_metrics, run_backtest
from accurate_trader.backtest.metrics import daily_equity, max_drawdown
from accurate_trader.cli import main
from accurate_trader.costs import ZERO_COSTS, Product, SlippageModel
from accurate_trader.data import CandleStore
from accurate_trader.models import Interval
from accurate_trader.strategies import SmaCross

from conftest import Scripted, make_candles


def test_max_drawdown():
    assert max_drawdown(pd.Series([100.0, 120.0, 90.0, 130.0, 117.0])) == pytest.approx(0.25)
    assert max_drawdown(pd.Series([1.0, 2.0, 3.0])) == 0.0


def test_daily_equity_takes_the_last_bar_of_each_day():
    index = pd.DatetimeIndex(
        ["2025-01-06 09:15", "2025-01-06 15:29", "2025-01-07 09:15"], tz="Asia/Kolkata"
    )
    daily = daily_equity(pd.Series([1.0, 2.0, 3.0], index=index))
    assert daily.tolist() == [2.0, 3.0]


def test_metrics_for_a_known_set_of_trades():
    # Buy 100 at 100 and sell at 110, then buy 100 at 110 and sell at 99: +1000 then -1100.
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (110, 110, 110, 110),
            (110, 110, 110, 110), (99, 99, 99, 99), (99, 99, 99, 99)]
    frame = make_candles(rows, "2025-01-06", "1D")
    actions = {
        0: lambda ctx: ctx.buy("X", 100, Product.DELIVERY),
        1: lambda ctx: ctx.close("X", Product.DELIVERY),
        2: lambda ctx: ctx.buy("X", 100, Product.DELIVERY),
        3: lambda ctx: ctx.close("X", Product.DELIVERY),
    }
    config = EngineConfig(capital=100_000.0, costs=ZERO_COSTS, slippage=SlippageModel(0))
    m = run_backtest(MarketData({"X": frame}), Scripted(actions), config).metrics()

    assert m["trades"] == 2 and m["enough_trades"] is False
    assert m["end_capital"] == pytest.approx(99_900.0)
    assert m["total_return_pct"] == pytest.approx(-0.1)
    assert m["win_rate_pct"] == pytest.approx(50.0)
    assert m["avg_win_pct"] == pytest.approx(10.0)
    assert m["avg_loss_pct"] == pytest.approx(-10.0)
    assert m["profit_factor"] == pytest.approx(1000 / 1100)
    assert m["net_pnl"] == pytest.approx(-100.0)
    # Peak 101,000 after the first trade, trough 99,900.
    assert m["max_drawdown_pct"] == pytest.approx(100 * 1100 / 101_000)
    text = format_metrics(m)
    assert "Win rate" in text and "inconclusive" in text


def test_command_line_backtest_runs_on_stored_candles(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(5)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 300)))
    frame = make_candles([(c, c * 1.01, c * 0.99, c) for c in closes], "2024-01-01", "1D")
    data_dir = tmp_path / "data"
    CandleStore(data_dir).write("TCS", Interval.parse("1d"), frame)
    monkeypatch.setenv("AT_DATA_DIR", str(data_dir))
    monkeypatch.chdir(tmp_path)

    out = tmp_path / "runs" / "demo"
    code = main(["backtest", "--strategy", SmaCross.name, "--symbols", "TCS", "--out", str(out)])
    assert code == 0
    assert "Maximum drawdown" in capsys.readouterr().out
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["trades"] > 0
    assert (out / "trades.csv").exists() and (out / "equity.csv").exists()


def test_command_line_backtest_reports_missing_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AT_DATA_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert main(["backtest", "--strategy", SmaCross.name, "--symbols", "TCS"]) == 1
    assert "Run `at download` first" in capsys.readouterr().out

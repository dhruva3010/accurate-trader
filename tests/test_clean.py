from datetime import date

import numpy as np
import pandas as pd
import pytest

from accurate_trader.cli import main
from accurate_trader.data import CandleStore, big_falls, clean_daily
from accurate_trader.models import Interval

DAY = Interval.parse("1d")


def daily(closes, start="2020-01-01", volume=1000.0):
    closes = np.asarray(closes, dtype="float64")
    index = pd.bdate_range(start, periods=len(closes), tz="Asia/Kolkata", name="ts")
    return pd.DataFrame(
        {"open": closes, "high": closes, "low": closes, "close": closes, "volume": volume, "oi": 0.0},
        index=index,
    )


def wavy(n, level=100.0):
    """Prices that change every day by a little."""
    return level * (1 + 0.01 * np.sin(np.arange(n)))


def test_good_candles_are_returned_untouched():
    frame = daily(wavy(400))
    cleaned, notes = clean_daily("TCS", frame)
    assert notes == []
    pd.testing.assert_frame_equal(cleaned, frame)


def test_rows_with_a_zero_price_are_dropped():
    frame = daily(wavy(50))
    frame.iloc[10, frame.columns.get_loc("low")] = 0.0
    frame.iloc[11, frame.columns.get_loc("close")] = np.nan
    cleaned, notes = clean_daily("X", frame)
    assert len(cleaned) == 48
    assert notes == ["dropped 2 rows with a zero or missing price"]


def test_rows_from_before_a_long_gap_are_dropped():
    early = daily(wavy(20, 56.0), "2015-01-01")
    listed = daily(wavy(100, 317.0), "2019-09-19")
    cleaned, notes = clean_daily("360ONE", pd.concat([early, listed]))
    assert cleaned.index[0].date() == date(2019, 9, 19)
    assert len(cleaned) == 100
    assert "gap of" in notes[0] and "dropped 20 rows before 2019-09-19" in notes[0]


def test_history_before_an_impossible_jump_is_dropped():
    closes = np.concatenate([wavy(30, 16.0), wavy(30, 32.0)])
    cleaned, notes = clean_daily("NMDC", daily(closes))
    assert len(cleaned) == 30
    assert cleaned["close"].min() > 30
    assert "no overlap between the two days" in notes[0]


def test_a_real_surge_that_overlaps_the_previous_day_is_left_alone():
    # YESBANK on 2020-03-17: opened near the previous close and ran up 58% during the day.
    frame = daily(np.concatenate([wavy(30, 37.0), wavy(30, 58.0)]))
    day = frame.index[30]
    frame.loc[day, ["open", "low", "high", "close"]] = [40.4, 39.0, 64.0, 58.65]
    cleaned, notes = clean_daily("YESBANK", frame)
    assert notes == []
    pd.testing.assert_frame_equal(cleaned, frame)


def test_coarsely_rounded_early_prices_are_dropped():
    # 300 days moving only in steps of 0.50, then normal prices.
    coarse = np.repeat([1.0, 0.5, 1.0, 1.5, 1.0, 0.5], 50)
    closes = np.concatenate([coarse, np.linspace(1.5, 2.0, 5), wavy(300, 100.0) / 50])
    cleaned, notes = clean_daily("BAJFINANCE", daily(closes))
    assert "too coarse" in notes[-1]
    assert len(cleaned) <= 306
    unchanged = (cleaned["close"].diff() == 0).mean()
    assert unchanged < 0.4


def test_a_listed_demerger_is_adjusted_out_and_turnover_is_kept():
    closes = np.concatenate([wavy(40, 4900.0), wavy(40, 2800.0)])
    frame = daily(closes, "2025-02-10")  # the 41st business day is 2025-04-07
    assert frame.index[40].date() == date(2025, 4, 7)
    # The ex-date opens at a stale price and only finds its level by the close.
    frame.iloc[40, frame.columns.get_loc("open")] = 4400.0
    frame.iloc[40, frame.columns.get_loc("high")] = 4400.0
    before, ex_day = frame.iloc[39], frame.iloc[40]
    factor = ex_day["close"] / before["close"]

    cleaned, notes = clean_daily("SIEMENS", frame)
    assert len(cleaned) == 80
    assert cleaned.iloc[39]["close"] == pytest.approx(before["close"] * factor)
    assert cleaned.iloc[39]["volume"] == pytest.approx(before["volume"] / factor)
    # No fall is left on the ex-date, whose candle is flattened to its close.
    assert cleaned.iloc[39]["close"] == pytest.approx(ex_day["close"])
    assert cleaned.iloc[40][["open", "high", "low", "close"]].tolist() == [ex_day["close"]] * 4
    assert cleaned.iloc[40]["volume"] == ex_day["volume"]
    pd.testing.assert_frame_equal(cleaned.iloc[41:], frame.iloc[41:])
    assert big_falls(cleaned) == []
    assert "demerger" in notes[0]


def test_a_real_crash_is_left_alone_and_reported():
    closes = np.concatenate([wavy(40, 36.8), wavy(40, 16.15)])
    frame = daily(closes)
    cleaned, notes = clean_daily("YESBANK", frame)
    assert notes == []
    pd.testing.assert_frame_equal(cleaned, frame)
    falls = big_falls(cleaned)
    assert len(falls) == 1 and falls[0][0] == frame.index[40].date()


def test_the_same_fall_in_an_unlisted_symbol_is_not_treated_as_a_demerger():
    closes = np.concatenate([wavy(40, 4900.0), wavy(40, 2800.0)])
    cleaned, notes = clean_daily("OTHER", daily(closes, "2025-02-10"))
    assert notes == [] and len(big_falls(cleaned)) == 1


def test_check_data_lists_changes_and_unexplained_falls(tmp_path, monkeypatch, capsys):
    store = CandleStore(tmp_path / "data")
    store.write("GOOD", DAY, daily(wavy(60)))
    store.write("CRASH", DAY, daily(np.concatenate([wavy(40, 36.8), wavy(40, 16.15)])))
    store.write("EARLY", DAY, pd.concat([daily(wavy(20), "2015-01-01"), daily(wavy(60), "2019-09-19")]))
    monkeypatch.setenv("AT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    assert main(["check-data"]) == 0
    out = capsys.readouterr().out
    assert "EARLY" in out and "gap of" in out
    assert "CRASH" in out and "UNEXPLAINED fall" in out
    assert "3 symbols checked. Cleaning changes 1. 1 one-day falls" in out


def test_backtests_read_cleaned_candles_unless_asked_for_raw(tmp_path, monkeypatch, capsys):
    store = CandleStore(tmp_path / "data")
    frame = pd.concat([daily(wavy(20), "2015-01-01"), daily(wavy(60), "2019-09-19")])
    store.write("EARLY", DAY, frame)
    monkeypatch.setenv("AT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)

    args = ["backtest", "--strategy", "sma-cross", "--symbols", "EARLY", "--out"]
    assert main(args + ["clean"]) == 0
    assert "Cleaning changed 1 symbols" in capsys.readouterr().out
    assert main(args + ["raw", "--raw"]) == 0
    assert "Cleaning changed" not in capsys.readouterr().out
    rows = lambda name: len(pd.read_csv(tmp_path / name / "equity.csv"))
    assert (rows("clean"), rows("raw")) == (60, 80)

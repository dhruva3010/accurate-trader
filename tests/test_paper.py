from datetime import date

import numpy as np
import pandas as pd
import pytest

from accurate_trader.backtest import EngineConfig, MarketData, run_backtest
from accurate_trader.cli import main
from accurate_trader.costs import ZERO_COSTS, Product, SlippageModel
from accurate_trader.data import CandleStore
from accurate_trader.models import Interval
from accurate_trader.paper import Account, last_complete_day, most_traded, step
from accurate_trader.strategies import MomentumRotation

DAYS = pd.bdate_range("2024-01-01", periods=420, tz="Asia/Kolkata", name="ts")
#: Daily growth of each test stock. A and B are always the two strongest.
GROWTH = {"A": 0.0030, "B": 0.0020, "C": 0.0010, "D": 0.0002, "E": -0.0010}
PARAMS = {"top_n": 2, "min_turnover": 0.0, "enter_on_start": True}
OPENING = DAYS[400]


def stock(growth, days=DAYS, wobble=0.004):
    steps = np.arange(len(days))
    close = 100.0 * np.exp(growth * steps) * (1.0 + wobble * np.sin(steps * 1.7))
    return pd.DataFrame(
        {"open": close * 0.999, "high": close * 1.01, "low": close * 0.99, "close": close,
         "volume": 1_000_000.0, "oi": 0.0},
        index=days,
    )


def frames_through(day):
    return {s: f[f.index <= day] for s, f in ((s, stock(g)) for s, g in GROWTH.items())}


def evening(day):
    return day + pd.Timedelta(hours=18)


def open_account(folder, **changes):
    fields = dict(
        name="test", strategy="momentum", params=PARAMS, symbols=sorted(GROWTH),
        capital=100_000.0, slippage_bps=5.0, trade_from=OPENING.date(),
    )
    Account(**(fields | changes)).save(folder)
    return folder


# ---- engine and strategy support ------------------------------------


def test_trade_from_opens_the_account_late_but_keeps_earlier_bars_as_history(candles, scripted):
    seen = {}

    def buy(ctx):
        seen["history"] = len(ctx.history("TCS").close)
        ctx.buy("TCS", 10, Product.DELIVERY)

    frame = candles([(100, 101, 99, 100)] * 6, start="2025-01-06", freq="B")
    config = EngineConfig(capital=10_000.0, costs=ZERO_COSTS, slippage=SlippageModel(0),
                          trade_from=date(2025, 1, 9), close_at_end=False)
    result = run_backtest(MarketData({"TCS": frame}), scripted({0: buy}), config)

    # The strategy first ran on 9 January, the fourth bar, and could read all four.
    assert seen["history"] == 4
    assert [ts.date().isoformat() for ts in result.equity.index] == ["2025-01-09", "2025-01-10", "2025-01-13"]
    assert result.fills["ts"].iloc[0].date() == date(2025, 1, 10)
    # With close_at_end off the position is still held and is reported.
    assert result.positions[["symbol", "qty"]].values.tolist() == [["TCS", 10]]
    assert result.trades.empty


def test_momentum_can_buy_its_first_portfolio_on_the_first_day():
    frames = frames_through(DAYS[-1])
    # B slides just after the account opens, so a later rebalance has work to do.
    slide = np.where(np.arange(len(DAYS)) > 402, 0.95 ** (np.arange(len(DAYS)) - 402), 1.0)
    frames["B"] = frames["B"].mul(pd.Series(slide, index=DAYS), axis=0).assign(volume=1_000_000.0)
    config = EngineConfig(capital=100_000.0, trade_from=OPENING.date(), close_at_end=False)

    waiting = run_backtest(MarketData(frames), MomentumRotation(top_n=2, min_turnover=0.0), config)
    first_order = waiting.orders["created_ts"].min()
    assert (first_order.year, first_order.month) != (OPENING.year, OPENING.month)

    eager = run_backtest(MarketData(frames), MomentumRotation(**PARAMS), config)
    assert eager.orders["created_ts"].min() == OPENING
    assert sorted(eager.orders[eager.orders["created_ts"] == OPENING]["symbol"]) == ["A", "B"]
    # Later rebalances still happen only on the first trading day of a month.
    later = eager.orders[eager.orders["created_ts"] > OPENING]
    assert later[["symbol", "side"]].values.tolist() == [["B", "SELL"], ["C", "BUY"]]
    month_starts = {DAYS[(DAYS.year == y) & (DAYS.month == m)][0] for y, m in {(d.year, d.month) for d in DAYS}}
    assert set(later["created_ts"]) <= month_starts


# ---- choosing days and symbols --------------------------------------


def test_a_half_published_day_is_left_out():
    frames = frames_through(DAYS[-1])
    for symbol in "BCDE":
        frames[symbol] = frames[symbol].iloc[:-1]  # only A has the newest day so far
    day, skipped = last_complete_day(frames)
    assert day == DAYS[-2]
    assert skipped == [DAYS[-1].date()]

    day, skipped = last_complete_day(frames_through(DAYS[-1]))
    assert (day, skipped) == (DAYS[-1], [])


def test_completeness_is_judged_on_the_watched_symbols_only():
    frames = frames_through(DAYS[-1])
    for symbol in "CDE":
        frames[symbol] = frames[symbol].iloc[:-3]  # not refreshed today, and not watched
    day, skipped = last_complete_day(frames, watch=["A", "B"])
    assert (day, skipped) == (DAYS[-1], [])


def test_most_traded_ranks_by_median_traded_value_and_skips_stale_symbols():
    frames = frames_through(DAYS[-1])
    frames["E"] = frames["E"].assign(volume=50_000_000.0)
    frames["D"] = frames["D"].iloc[:-30]  # stopped trading weeks ago
    assert most_traded(frames, DAYS[-1], 2) == ["E", "A"]
    assert "D" not in most_traded(frames, DAYS[-1], 10)


# ---- the account -----------------------------------------------------


def test_orders_are_published_first_and_filled_at_the_next_open(tmp_path):
    folder = open_account(tmp_path / "acct")

    first = step(folder, frames_through(OPENING), now=evening(OPENING))
    assert first.data_through == OPENING.date()
    assert sorted(first.next_orders["symbol"]) == ["A", "B"]
    assert first.new_orders == 2 and first.fills.empty and first.positions.empty
    assert first.equity == pytest.approx(100_000.0)

    second = step(folder, frames_through(DAYS[401]), now=evening(DAYS[401]))
    assert second.new_orders == 0 and second.next_orders.empty
    assert sorted(second.positions["symbol"]) == ["A", "B"]
    assert second.fills["on_time"].tolist() == [True, True]
    assert second.fills["date"].tolist() == [DAYS[401].date().isoformat()] * 2
    # Bought at the open plus 5 basis points of assumed slippage.
    row = second.fills.iloc[0]
    assert row["price"] == pytest.approx(row["open"] * 1.0005)
    assert second.differences == []
    assert "No order is sent to any broker" in second.status
    assert (folder / "status.md").read_text(encoding="utf-8") == second.status
    assert set((folder / "watch.txt").read_text().split()) >= {"A", "B"}


def test_a_fill_whose_order_was_published_after_the_open_is_marked_late(tmp_path):
    folder = open_account(tmp_path / "acct")
    result = step(folder, frames_through(DAYS[401]), now=evening(DAYS[401]))
    assert result.fills["on_time"].tolist() == [False, False]
    assert "0 had their order published before that session opened, 2 did not" in result.status


def test_the_journal_is_never_rewritten_and_differences_are_reported(tmp_path):
    folder = open_account(tmp_path / "acct")
    step(folder, frames_through(OPENING), now=evening(OPENING))
    journal = folder / "orders.csv"
    original = journal.read_text(encoding="utf-8")
    assert original.count(evening(OPENING).isoformat(timespec="seconds")) == 2

    # Later steps add nothing for orders already published and keep their times.
    step(folder, frames_through(DAYS[405]), now=evening(DAYS[405]))
    assert journal.read_text(encoding="utf-8") == original

    # An order that was published but that the stored candles no longer produce.
    journal.write_text(
        original + f"{evening(OPENING).isoformat()},{OPENING.date()},E,BUY,7,90.0\n", encoding="utf-8"
    )
    result = step(folder, frames_through(DAYS[405]), now=evening(DAYS[405]))
    assert len(result.differences) == 1 and "BUY E" in result.differences[0]
    assert "no longer produce it" in result.status


def test_incomplete_days_do_not_move_the_account(tmp_path):
    folder = open_account(tmp_path / "acct")
    frames = frames_through(DAYS[401])
    for symbol in "BCDE":
        frames[symbol] = frames[symbol].iloc[:-1]
    result = step(folder, frames, now=evening(DAYS[401]))
    assert result.data_through == OPENING.date()
    assert result.skipped_days == [DAYS[401].date()]
    assert result.fills.empty and len(result.next_orders) == 2
    assert "Left out because their candles are incomplete" in result.status


def test_a_holding_whose_candles_stop_is_reported(tmp_path):
    # Sixty quiet stocks beside the five, so that one missing symbol does not
    # make a whole day look half-published.
    quiet = {f"Q{i:02d}": stock(0.0001 * (i % 5)) for i in range(60)}
    folder = open_account(tmp_path / "acct", symbols=sorted(GROWTH) + sorted(quiet))
    step(folder, frames_through(OPENING) | {s: f[f.index <= OPENING] for s, f in quiet.items()},
         now=evening(OPENING))

    frames = frames_through(DAYS[410]) | {s: f[f.index <= DAYS[410]] for s, f in quiet.items()}
    frames["B"] = frames["B"][frames["B"].index <= DAYS[405]]  # B stops trading while held
    result = step(folder, frames, now=evening(DAYS[410]))

    assert result.data_through == DAYS[410].date()
    assert sorted(result.positions["symbol"]) == ["A", "B"]
    assert len(result.differences) == 1
    assert result.differences[0].startswith(
        f"B is held or on order but has no candle after {DAYS[405].date()}"
    )
    assert "- B is held" in result.status


def test_nothing_happens_before_the_opening_date(tmp_path):
    folder = open_account(tmp_path / "acct")
    result = step(folder, frames_through(DAYS[399]), now=evening(DAYS[399]))
    assert result.equity == 100_000.0 and result.new_orders == 0
    assert "nothing has happened" in result.status
    assert not (folder / "orders.csv").exists()


def test_slippage_is_measured_from_one_minute_candles(tmp_path):
    folder = open_account(tmp_path / "acct")
    step(folder, frames_through(OPENING), now=evening(OPENING))
    opens = {s: float(stock(g).at[DAYS[401], "open"]) for s, g in GROWTH.items()}

    def minutes(symbol, day):
        if symbol != "A":
            return pd.DataFrame()
        index = pd.date_range(f"{day} 09:15", periods=6, freq="1min", tz="Asia/Kolkata", name="ts")
        # First minute trades 10 basis points above the open, the next four 30 above.
        level = opens["A"] * np.array([1.001, 1.003, 1.003, 1.003, 1.003, 1.05])
        return pd.DataFrame({"open": level, "high": level, "low": level, "close": level,
                             "volume": 100.0, "oi": 0.0}, index=index)

    result = step(folder, frames_through(DAYS[401]), now=evening(DAYS[401]), minute_reader=minutes)
    a = result.fills.set_index("symbol").loc["A"]
    assert a["first_minute_bps"] == pytest.approx(10.0)
    assert a["five_minute_bps"] == pytest.approx((10.0 + 4 * 30.0) / 5)
    assert result.unmeasured_fills["symbol"].tolist() == ["B"]
    assert "Measured on 1 fills" in result.status


def test_benchmark_return_is_over_the_same_days(tmp_path):
    folder = open_account(tmp_path / "acct", benchmark="NIFTYBEES")
    bench = stock(0.001)
    result = step(folder, frames_through(DAYS[410]), now=evening(DAYS[410]), benchmark=bench)
    expected = 100.0 * (bench.at[DAYS[410], "close"] / bench.at[OPENING, "close"] - 1.0)
    assert result.benchmark_return_pct == pytest.approx(expected)


def test_an_account_cannot_be_opened_twice(tmp_path):
    folder = open_account(tmp_path / "acct")
    with pytest.raises(FileExistsError):
        open_account(folder)
    assert Account.load(folder).trade_from == OPENING.date()
    with pytest.raises(FileNotFoundError):
        Account.load(tmp_path / "nowhere")


# ---- command line ----------------------------------------------------


def test_command_line_opens_and_steps_an_account(tmp_path, monkeypatch, capsys):
    store = CandleStore(tmp_path / "data")
    for symbol, frame in frames_through(DAYS[401]).items():
        store.write(symbol, Interval.parse("1d"), frame)
    monkeypatch.setenv("AT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)

    start = ["paper-start", "--dir", "paper/test", "--strategy", "momentum", "--symbols", "A,B,C,D,E",
             "--param", "top_n=2", "--param", "min_turnover=0", "--param", "enter_on_start=true",
             "--capital", "100000", "--from", OPENING.date().isoformat()]
    assert main(start) == 0
    assert main(["paper-step", "--dir", "paper/test"]) == 0
    out = capsys.readouterr().out
    assert "No order is sent to any broker" in out
    assert "## Holdings (2)" in out
    assert (tmp_path / "paper/test/orders.csv").exists()

    with pytest.raises(SystemExit, match="already exists"):
        main(start)
    with pytest.raises(SystemExit, match="No paper account"):
        main(["paper-step", "--dir", "paper/none"])
    with pytest.raises(SystemExit, match="Bad --param"):
        main(["paper-start", "--dir", "paper/bad", "--strategy", "momentum", "--symbols", "A",
              "--param", "nope=1"])


def test_update_asks_only_for_days_after_each_symbols_last_stored_day(tmp_path, monkeypatch, capsys):
    store = CandleStore(tmp_path / "data")
    day = Interval.parse("1d")
    for symbol, frame in frames_through(DAYS[401]).items():
        # E listed late, inside the history window. That must not cost an extra request.
        store.write(symbol, day, frame.iloc[300:] if symbol == "E" else frame)
    store.write("D", day, frames_through(DAYS[398])["D"], replace=True)  # D is three days behind
    monkeypatch.setenv("AT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    open_account(tmp_path / "paper/test")

    asked = []

    class Feed:
        def instrument(self, symbol):
            return symbol

        def historical_candles(self, symbol, interval, start, end):
            if interval != day:
                return stock(0.0).iloc[:0]  # no 1-minute candles to measure slippage with
            asked.append((symbol, start))
            return stock(GROWTH[symbol])[lambda f: f.index >= pd.Timestamp(start, tz="Asia/Kolkata")]

    monkeypatch.setattr("accurate_trader.cli._broker", lambda settings: Feed())
    assert main(["paper-step", "--dir", "paper/test", "--update", "all"]) == 0

    # One request per symbol, starting one stored day before its last (to compare closes).
    assert sorted(asked) == [
        ("A", DAYS[400].date()), ("B", DAYS[400].date()), ("C", DAYS[400].date()),
        ("D", DAYS[397].date()), ("E", DAYS[400].date()),
    ]
    assert "Daily candles: 5 symbols updated, 0 failed, 0 had their history replaced" in capsys.readouterr().out
    assert store.coverage("D", day)[1] == DAYS[-1].date()


def test_update_names_the_symbols_whose_history_was_replaced(tmp_path, monkeypatch, capsys):
    store = CandleStore(tmp_path / "data")
    day = Interval.parse("1d")
    for symbol, frame in frames_through(DAYS[401]).items():
        if symbol == "B":  # stored before a 2-for-1 split: every price is twice the broker's
            frame = frame.assign(**{c: frame[c] * 2 for c in ("open", "high", "low", "close")})
        store.write(symbol, day, frame)
    monkeypatch.setenv("AT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    open_account(tmp_path / "paper/test")

    class Feed:
        def instrument(self, symbol):
            return symbol

        def historical_candles(self, symbol, interval, start, end):
            if interval != day:
                return stock(0.0).iloc[:0]
            return stock(GROWTH[symbol])[lambda f: f.index >= pd.Timestamp(start, tz="Asia/Kolkata")]

    monkeypatch.setattr("accurate_trader.cli._broker", lambda settings: Feed())
    assert main(["paper-step", "--dir", "paper/test", "--update", "all"]) == 0

    out = capsys.readouterr().out
    assert "1 had their history replaced after a split or bonus." in out
    assert "  History replaced: B\n" in out
    stored = store.read("B", day)["close"]
    assert stored.iloc[0] == pytest.approx(stock(GROWTH["B"])["close"].iloc[0])

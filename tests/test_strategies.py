import numpy as np
import pandas as pd
import pytest

from accurate_trader.backtest import EngineConfig, MarketData, find_lookahead, run_backtest
from accurate_trader.costs import ZERO_COSTS, SlippageModel
from accurate_trader.strategies import (
    REGISTRY,
    IndexTrend,
    MomentumRotation,
    OpeningRangeBreakout,
    Rsi2Pullback,
    VwapTrend,
)
from accurate_trader.strategies.indicators import atr, rsi, session_vwap, sma, top_by_turnover

FREE = dict(costs=ZERO_COSTS, slippage=SlippageModel(0))


def backtest(frames, strategy, capital=100_000.0, **overrides):
    return run_backtest(MarketData(frames), strategy, EngineConfig(capital=capital, **FREE, **overrides))


def daily_frame(closes, start="2023-01-02", volume=1_000_000.0):
    closes = np.asarray(closes, dtype="float64")
    index = pd.bdate_range(start, periods=len(closes), tz="Asia/Kolkata", name="ts")
    return pd.DataFrame(
        {"open": closes, "high": closes * 1.005, "low": closes * 0.995, "close": closes,
         "volume": volume, "oi": 0.0},
        index=index,
    )


# ---- indicators ------------------------------------------------------


def test_sma_needs_a_full_window():
    out = sma(pd.Series([1.0, 2.0, 3.0, 4.0]), 3)
    assert out.isna().tolist() == [True, True, False, False]
    assert out.iloc[-1] == pytest.approx(3.0)


def test_rsi_extremes_and_a_hand_computed_value():
    assert rsi(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 2).iloc[-1] == pytest.approx(100.0)
    assert rsi(pd.Series([5.0, 4.0, 3.0, 2.0, 1.0]), 2).iloc[-1] == pytest.approx(0.0)
    # Changes +1, +1, -1 with Wilder smoothing over 2: avg gain 0.5, avg loss 0.5.
    assert rsi(pd.Series([10.0, 11.0, 12.0, 11.0]), 2).iloc[-1] == pytest.approx(50.0)


def test_atr_uses_gaps_from_the_previous_close():
    high = pd.Series([10.0, 12.0, 15.0])
    low = pd.Series([9.0, 11.0, 14.0])
    close = pd.Series([9.5, 11.5, 14.5])
    # True ranges: 1.0, max(1, 12-9.5, |11-9.5|)=2.5, max(1, 15-11.5, |14-11.5|)=3.5
    assert atr(high, low, close, 2).iloc[-1] == pytest.approx(3.0)


def test_session_vwap_restarts_each_day():
    index = pd.DatetimeIndex(
        ["2025-01-06 09:15", "2025-01-06 09:20", "2025-01-07 09:15"], tz="Asia/Kolkata"
    )
    frame = pd.DataFrame(
        {"open": [10, 20, 50], "high": [10, 20, 50], "low": [10, 20, 50],
         "close": [10.0, 20.0, 50.0], "volume": [100.0, 300.0, 10.0]},
        index=index,
    )
    assert session_vwap(frame).tolist() == pytest.approx([10.0, 17.5, 50.0])


# ---- opening range breakout ------------------------------------------


def orb_day(day, opening, after, opening_volume=1000.0):
    """One day of 1-minute bars: five opening bars, some later bars, one at 15:15."""
    times = [f"09:{15 + i:02d}" for i in range(5 + len(after))] + ["15:15"]
    rows = (
        [(*bar, opening_volume) for bar in opening]
        + [(*bar, 1000.0) for bar in after]
        + [(after[-1][3],) * 4 + (1000.0,)]
    )
    index = pd.DatetimeIndex([f"{day.date()} {t}" for t in times], tz="Asia/Kolkata", name="ts")
    return pd.DataFrame(rows, index=index, columns=["open", "high", "low", "close", "volume"]).assign(oi=0.0)


QUIET = [(100, 100.5, 99.5, 100)] * 5
QUIET_AFTER = [(100, 100.5, 99.5, 100)] * 3


def orb_frames(final_days: dict[str, tuple]):
    """Fifteen quiet days for every symbol, then one final day described per symbol."""
    days = pd.bdate_range("2025-01-06", periods=16)
    frames = {}
    for symbol, (opening, after, volume) in final_days.items():
        parts = [orb_day(d, QUIET, QUIET_AFTER) for d in days[:-1]]
        parts.append(orb_day(days[-1], opening, after, volume))
        frames[symbol] = pd.concat(parts)
    return frames, days[-1]


def orb(**params):
    # The synthetic days trade only a few thousand shares, so drop the liquidity floor.
    return OpeningRangeBreakout(min_avg_volume=0.0, **params)


GREEN = [(100, 100.2, 99.8, 100.1)] * 4 + [(100.1, 100.5, 100.0, 100.4)]  # closes above its open
RED = [(100, 100.2, 99.8, 99.9)] * 4 + [(99.9, 100.0, 99.5, 99.6)]  # closes below its open
BREAK_UP = [(100.45, 100.7, 100.45, 100.6), (100.6, 101.0, 100.6, 101.0)]
BREAK_DOWN = [(99.55, 99.55, 99.3, 99.4), (99.4, 99.4, 99.0, 99.0)]


def test_orb_buys_the_breakout_of_a_green_opening_range_on_high_volume():
    frames, last = orb_frames({"A": (GREEN, BREAK_UP, 5000.0), "B": (QUIET, QUIET_AFTER, 500.0)})
    result = backtest(frames, orb(top_n=5))

    assert result.orders[result.orders["origin"] == "strategy"]["symbol"].tolist() == ["A"]
    order = result.orders.iloc[0]
    assert order["created_ts"] == pd.Timestamp(f"{last.date()} 09:19", tz="Asia/Kolkata")
    assert (order["side"], order["type"], order["price"]) == ("BUY", "STOP", 100.5)
    # Quiet days have a true range of 1.0, so ATR is 1.0 and the stop sits 0.10 away.
    assert order["stop_loss"] == pytest.approx(100.4)
    # Risk sizing would allow 10,000 shares; the cap of equity / top_n binds first.
    assert order["qty"] == int(0.98 * 100_000 / 5 / 100.5)

    trade = result.trades.iloc[0]
    assert (trade["direction"], trade["exit_reason"]) == ("LONG", "squareoff")
    assert trade["entry_price"] == pytest.approx(100.5)
    assert trade["exit_price"] == pytest.approx(101.0)


def test_orb_shorts_the_breakdown_of_a_red_opening_range():
    frames, _ = orb_frames({"A": (RED, BREAK_DOWN, 5000.0)})
    result = backtest(frames, orb())
    order = result.orders.iloc[0]
    assert (order["side"], order["price"]) == ("SELL", 99.5)
    assert order["stop_loss"] == pytest.approx(99.6)
    trade = result.trades.iloc[0]
    assert trade["direction"] == "SHORT" and trade["net_pnl"] > 0


def test_orb_ignores_normal_volume_and_takes_only_the_top_ranked():
    frames, _ = orb_frames(
        {"A": (GREEN, BREAK_UP, 3000.0), "B": (GREEN, BREAK_UP, 9000.0), "C": (GREEN, BREAK_UP, 900.0)}
    )
    result = backtest(frames, orb(top_n=1))
    assert result.orders[result.orders["origin"] == "strategy"]["symbol"].tolist() == ["B"]
    both = backtest(frames, orb(top_n=2))
    assert sorted(both.orders[both.orders["origin"] == "strategy"]["symbol"]) == ["A", "B"]


def test_orb_does_not_trade_before_it_has_two_weeks_of_history():
    frames, _ = orb_frames({"A": (GREEN, BREAK_UP, 5000.0)})
    short_history = {"A": frames["A"][frames["A"].index >= frames["A"].index[-8 * 10]]}
    assert backtest(short_history, orb()).orders.empty


def test_orb_passes_the_lookahead_check():
    frames, last = orb_frames({"A": (GREEN, BREAK_UP, 5000.0), "B": (RED, BREAK_DOWN, 4000.0)})
    data = MarketData(frames)
    assert len(backtest(frames, orb()).trades) == 2  # the check below compares real orders
    for cut in ("09:19", "09:20", "09:21"):
        cutoff = pd.Timestamp(f"{last.date()} {cut}", tz="Asia/Kolkata")
        assert find_lookahead(orb, data, cutoff, EngineConfig(**FREE)) == []


# ---- VWAP trend ------------------------------------------------------


def vwap_frame():
    closes = [100, 101, 102, 103, 99, 97, 96, 95]  # above VWAP for four bars, then below
    index = pd.date_range("2025-01-06 09:15", periods=len(closes), freq="5min", tz="Asia/Kolkata", name="ts")
    frame = pd.DataFrame(
        {"open": closes, "high": closes, "low": closes, "close": closes, "volume": 1000.0, "oi": 0.0},
        index=index,
    ).astype("float64")
    late = frame.iloc[[-1]].copy()
    late.index = pd.DatetimeIndex(["2025-01-06 15:15"], tz="Asia/Kolkata", name="ts")
    return pd.concat([frame, late])


def test_vwap_trend_goes_long_above_vwap_and_flips_short_below():
    result = backtest({"N": vwap_frame()}, VwapTrend())
    assert result.trades["direction"].tolist() == ["LONG", "SHORT"]
    assert result.fills["tag"].tolist() == ["vwap_above", "vwap_below", "squareoff"]
    # First bar's close equals VWAP, so the first order follows the second bar.
    assert result.fills.iloc[0]["ts"].strftime("%H:%M") == "09:25"


def test_vwap_trend_can_be_long_only():
    result = backtest({"N": vwap_frame()}, VwapTrend(allow_short=False))
    assert result.trades["direction"].tolist() == ["LONG"]
    assert result.fills["tag"].tolist() == ["vwap_above", "vwap_below"]


def test_vwap_trend_passes_the_lookahead_check():
    data = MarketData({"N": vwap_frame()})
    cutoff = pd.Timestamp("2025-01-06 09:35", tz="Asia/Kolkata")
    assert find_lookahead(VwapTrend, data, cutoff, EngineConfig(**FREE)) == []


# ---- momentum rotation -----------------------------------------------


def momentum_frames(days=520):
    """Six stocks with steady but different drifts. FAST and QUICK lead, then fade."""
    rng = np.random.default_rng(42)
    drifts = {"FAST": 0.0030, "QUICK": 0.0025, "MID": 0.0010, "SLOW": 0.0003, "FLAT": 0.0, "DOWN": -0.0010}
    frames = {}
    for symbol, drift in drifts.items():
        path = np.full(days, drift)
        if symbol in ("FAST", "QUICK"):
            path[400:] = -0.0040  # the leaders reverse after day 400
        if symbol in ("SLOW", "FLAT"):
            path[400:] = 0.0045  # and the laggards take over
        noise = rng.normal(0, 0.004, days)
        frames[symbol] = daily_frame(100 * np.exp(np.cumsum(path + noise)))
    return frames


def test_momentum_holds_the_leaders_then_rotates_when_they_fade():
    result = backtest(momentum_frames(), MomentumRotation(top_n=2, min_turnover=0.0))
    assert result.rejections.empty
    first_buys = result.fills[result.fills["tag"] == "momentum_entry"].head(2)
    assert sorted(first_buys["symbol"]) == ["FAST", "QUICK"]
    # No scores exist until a year of history has built up.
    assert first_buys["ts"].min() > pd.Timestamp("2023-12-01", tz="Asia/Kolkata")

    exits = result.fills[result.fills["tag"] == "momentum_exit"]
    assert {"FAST", "QUICK"} <= set(exits["symbol"])
    held_at_end = result.fills[result.fills["tag"] == "end_of_test"]["symbol"]
    assert sorted(held_at_end) == ["FLAT", "SLOW"]


def test_momentum_orders_only_on_the_first_trading_day_of_a_month():
    result = backtest(momentum_frames(), MomentumRotation(top_n=2, min_turnover=0.0))
    orders = result.orders[result.orders["origin"] == "strategy"]
    index = MarketData(momentum_frames()).frames["FAST"].index
    first_days = {ts for prev, ts in zip(index[:-1], index[1:]) if prev.month != ts.month}
    assert set(orders["created_ts"]) <= first_days


def test_momentum_rebalances_less_often_when_asked():
    monthly = backtest(momentum_frames(), MomentumRotation(top_n=2, min_turnover=0.0))
    quarterly = backtest(
        momentum_frames(), MomentumRotation(top_n=2, min_turnover=0.0, rebalance_months=3)
    )
    months = lambda r: r.orders["created_ts"].dt.strftime("%Y-%m").nunique()
    assert months(quarterly) < months(monthly)


def test_momentum_skips_illiquid_stocks_and_pauses_buys_in_a_weak_market():
    frames = momentum_frames()
    frames["FAST"]["volume"] = 10.0  # far too thin to trade
    result = backtest(frames, MomentumRotation(top_n=2, min_turnover=1e6))
    assert "FAST" not in set(result.fills["symbol"])

    falling = daily_frame(np.linspace(200, 100, 520))
    blocked = backtest(
        {**momentum_frames(), "MARKET": falling},
        MomentumRotation(top_n=2, min_turnover=0.0, market_filter="MARKET"),
    )
    assert blocked.fills.empty


def test_momentum_passes_the_lookahead_check():
    data = MarketData(momentum_frames())
    index = data.frames["FAST"].index
    for position in (300, 420, 480):
        problems = find_lookahead(
            lambda: MomentumRotation(top_n=2, min_turnover=0.0), data, index[position], EngineConfig(**FREE)
        )
        assert problems == []


# ---- RSI(2) pullback -------------------------------------------------


def pullback_closes(dip=(0.97, 0.96, 0.95), days=230):
    closes = list(100 * 1.002 ** np.arange(days))  # a steady uptrend, above its 200-day average
    top = closes[-1]
    closes += [top * level for level in dip]  # a sharp three-day dip
    closes += [top * 1.01, top * 1.02, top * 1.03]  # then a recovery
    return closes


def test_rsi2_buys_the_dip_in_an_uptrend_and_sells_the_recovery():
    frame = daily_frame(pullback_closes())
    result = backtest({"X": frame}, Rsi2Pullback())
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert (trade["entry_tag"], trade["exit_reason"]) == ("rsi2_entry", "rsi2_exit")
    # The first dip day already meets all three conditions, so the buy fills the next open.
    assert trade["entry_ts"] == frame.index[231]
    # Day 233 closes back above the 5-day average, so the sale fills on day 234's open.
    assert trade["exit_ts"] == frame.index[234]
    assert trade["net_pnl"] > 0


def test_rsi2_does_not_buy_dips_in_a_downtrend():
    falling = list(100 * 0.998 ** np.arange(230))
    frame = daily_frame(falling + [falling[-1] * 0.97, falling[-1] * 0.95, falling[-1] * 1.02])
    assert backtest({"X": frame}, Rsi2Pullback()).trades.empty


def test_rsi2_fills_limited_slots_with_the_lowest_rsi_first():
    frames = {
        "MILD": daily_frame(pullback_closes(dip=(0.995, 0.99, 0.985))),
        "DEEP": daily_frame(pullback_closes(dip=(0.97, 0.94, 0.91))),
        "DEEPER": daily_frame(pullback_closes(dip=(0.95, 0.90, 0.85))),
    }
    result = backtest(frames, Rsi2Pullback(max_positions=2))
    first_day = result.fills[result.fills["tag"] == "rsi2_entry"]["ts"].min()
    bought_first = result.fills[(result.fills["tag"] == "rsi2_entry") & (result.fills["ts"] == first_day)]
    assert len(bought_first) == 2
    # Never more than two positions at once.
    held = 0
    for fill in result.fills.itertuples():
        held += 1 if fill.side == "BUY" else -1
        assert held <= 2


def test_rsi2_passes_the_lookahead_check():
    frame = daily_frame(pullback_closes())
    data = MarketData({"X": frame})
    for position in (230, 231, 233):
        assert find_lookahead(Rsi2Pullback, data, frame.index[position], EngineConfig(**FREE)) == []


# ---- index trend filter ----------------------------------------------


def cycle_closes():
    up = 100 * 1.001 ** np.arange(300)
    down = up[-1] * 0.997 ** np.arange(1, 161)
    again = down[-1] * 1.003 ** np.arange(1, 201)
    return np.concatenate([up, down, again])


def test_index_trend_buys_above_the_average_and_sells_below_it():
    frame = daily_frame(cycle_closes())
    result = backtest({"NIFTYBEES": frame}, IndexTrend())
    assert result.fills["tag"].tolist()[:3] == ["trend_up", "trend_down", "trend_up"]
    # Orders are placed on the first trading day of a month and fill the next day.
    strategy_orders = result.orders[result.orders["origin"] == "strategy"]
    positions = [frame.index.get_loc(ts) for ts in strategy_orders["created_ts"]]
    assert all(frame.index[p].month != frame.index[p - 1].month for p in positions)
    assert positions[0] >= 199  # nothing before 200 days of history exist


def test_index_trend_can_take_its_signal_from_another_symbol():
    etf = daily_frame(np.full(660, 50.0))  # the ETF itself is flat, so only the signal matters
    result = backtest({"NIFTYBEES": etf, "NIFTY 50": daily_frame(cycle_closes())},
                      IndexTrend(signal_symbol="NIFTY 50"))
    assert set(result.fills["symbol"]) == {"NIFTYBEES"}
    assert result.fills["tag"].tolist()[:2] == ["trend_up", "trend_down"]


def test_index_trend_passes_the_lookahead_check():
    frame = daily_frame(cycle_closes())
    data = MarketData({"NIFTYBEES": frame})
    for position in (250, 380, 520):
        assert find_lookahead(IndexTrend, data, frame.index[position], EngineConfig(**FREE)) == []


def test_every_shortlisted_strategy_is_registered():
    assert {"orb", "vwap-trend", "momentum", "rsi2", "index-trend"} <= set(REGISTRY)


def test_orb_liquidity_floor_excludes_thin_stocks():
    frames, _ = orb_frames({"A": (GREEN, BREAK_UP, 5000.0)})
    assert backtest(frames, OpeningRangeBreakout(min_avg_volume=100_000.0)).orders.empty


# ---- stock lists known at the time -----------------------------------


def test_top_by_turnover_picks_the_most_traded_using_only_the_past():
    days = 200
    index = pd.bdate_range("2023-01-02", periods=days, tz="Asia/Kolkata")
    closes = pd.DataFrame(100.0, index=index, columns=["A", "B", "C"])
    volumes = pd.DataFrame({"A": 3000.0, "B": 2000.0, "C": 1000.0}, index=index)
    volumes.loc[index[100]:, "C"] = 9000.0  # C becomes the most traded from day 100

    member = top_by_turnover(closes, volumes, 2, days=20)
    assert not member.iloc[:9].any().any()  # too little history to rank anything
    assert member.iloc[50].to_dict() == {"A": True, "B": True, "C": False}
    # The median over 20 days turns once C has been busy for more than half of them.
    assert member.iloc[105].to_dict() == {"A": True, "B": True, "C": False}
    assert member.iloc[115].to_dict() == {"A": True, "B": False, "C": True}
    # What it said on a day does not change when later days are removed.
    earlier = top_by_turnover(closes.iloc[:106], volumes.iloc[:106], 2, days=20)
    pd.testing.assert_frame_equal(earlier, member.iloc[:106])


def test_momentum_ranks_only_the_most_traded_stocks_when_given_a_universe_size():
    frames = momentum_frames()
    for symbol in ("FAST", "QUICK"):
        frames[symbol]["volume"] = 1_000.0  # the leaders are the least traded
    everything = backtest(frames, MomentumRotation(top_n=2, min_turnover=0.0))
    assert {"FAST", "QUICK"} <= set(everything.fills["symbol"])
    limited = backtest(frames, MomentumRotation(top_n=2, min_turnover=0.0, universe_size=4))
    assert not limited.fills.empty
    assert not {"FAST", "QUICK"} & set(limited.fills["symbol"])

    data = MarketData(frames)
    index = data.frames["FAST"].index
    for position in (300, 420, 480):
        problems = find_lookahead(
            lambda: MomentumRotation(top_n=2, min_turnover=0.0, universe_size=4),
            data, index[position], EngineConfig(**FREE),
        )
        assert problems == []


def test_rsi2_buys_only_the_most_traded_stocks_when_given_a_universe_size():
    frames = {
        "BUSY": daily_frame(pullback_closes(), volume=5_000_000.0),
        "QUIET": daily_frame(pullback_closes(dip=(0.95, 0.90, 0.85)), volume=1_000.0),
    }
    both = backtest(frames, Rsi2Pullback())
    assert set(both.trades["symbol"]) == {"BUSY", "QUIET"}
    limited = backtest(frames, Rsi2Pullback(universe_size=1))
    assert set(limited.trades["symbol"]) == {"BUSY"}
    data = MarketData(frames)
    index = data.frames["BUSY"].index
    for position in (230, 231, 233):
        assert find_lookahead(
            lambda: Rsi2Pullback(universe_size=1), data, index[position], EngineConfig(**FREE)
        ) == []

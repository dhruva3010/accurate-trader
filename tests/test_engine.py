import numpy as np
import pandas as pd
import pytest

from accurate_trader.backtest import EngineConfig, MarketData, OrderType, find_lookahead, run_backtest
from accurate_trader.costs import ZERO_COSTS, CostModel, Product, SlippageModel
from accurate_trader.strategies import SmaCross, Strategy

from conftest import Scripted, make_candles

I, D = Product.INTRADAY, Product.DELIVERY


def run(rows, actions, start="2025-01-06 09:15", freq="1min", **overrides):
    frames = rows if isinstance(rows, dict) else {"X": make_candles(rows, start, freq)}
    settings = dict(capital=100_000.0, costs=ZERO_COSTS, slippage=SlippageModel(0))
    settings.update(overrides)
    return run_backtest(MarketData(frames), Scripted(actions), EngineConfig(**settings))


def fills(result):
    return [(f.side, f.qty, round(f.price, 4), f.tag) for f in result.fills.itertuples()]


# ---- when orders fill ------------------------------------------------


def test_market_order_fills_at_the_next_bars_open_never_the_same_bar():
    rows = [(100, 101, 99, 100), (102, 103, 101, 102), (104, 105, 103, 104)]
    result = run(rows, {0: lambda ctx: ctx.buy("X", 10, I)})
    assert fills(result) == [("BUY", 10, 102.0, ""), ("SELL", 10, 104.0, "forced_end_of_day")]
    assert result.fills.iloc[0]["ts"] == pd.Timestamp("2025-01-06 09:16", tz="Asia/Kolkata")
    assert result.trades.iloc[0]["net_pnl"] == pytest.approx(20.0)


def test_an_order_placed_on_the_last_bar_never_fills():
    rows = [(100, 101, 99, 100), (102, 103, 101, 102)]
    result = run(rows, {1: lambda ctx: ctx.buy("X", 10, I)})
    assert result.fills.empty


def test_slippage_worsens_market_fills_on_both_sides():
    rows = [(100, 100, 100, 100)] * 3
    result = run(rows, {0: lambda ctx: ctx.buy("X", 10, I)}, slippage=SlippageModel(bps=10))
    assert fills(result)[0][2] == pytest.approx(100.10)
    assert fills(result)[1][2] == pytest.approx(99.90)
    assert result.trades.iloc[0]["net_pnl"] == pytest.approx(-2.0)


def test_stop_order_fills_at_its_price_when_traded_through():
    rows = [(100, 101, 99, 100), (101, 102, 100, 101), (102, 104, 101, 103), (103, 103, 103, 103)]
    result = run(rows, {0: lambda ctx: ctx.buy("X", 10, I, type=OrderType.STOP, price=103)})
    assert fills(result)[0] == ("BUY", 10, 103.0, "")
    assert result.fills.iloc[0]["ts"].strftime("%H:%M") == "09:17"


def test_stop_order_fills_at_the_open_when_the_bar_gaps_past_it():
    rows = [(100, 101, 99, 100), (105, 106, 104, 105), (105, 105, 105, 105)]
    result = run(rows, {0: lambda ctx: ctx.buy("X", 10, I, type=OrderType.STOP, price=103)})
    assert fills(result)[0] == ("BUY", 10, 105.0, "")


def test_limit_order_fills_at_its_price_without_slippage():
    rows = [(100, 101, 99.5, 100), (100, 101, 98, 100), (100, 100, 100, 100)]
    result = run(
        rows,
        {0: lambda ctx: ctx.buy("X", 10, I, type=OrderType.LIMIT, price=99)},
        slippage=SlippageModel(bps=50),
    )
    assert fills(result)[0] == ("BUY", 10, 99.0, "")


def test_limit_order_gets_the_better_open_on_a_gap():
    rows = [(100, 101, 99.5, 100), (97, 98, 96, 97), (97, 97, 97, 97)]
    result = run(rows, {0: lambda ctx: ctx.buy("X", 10, I, type=OrderType.LIMIT, price=99)})
    assert fills(result)[0] == ("BUY", 10, 97.0, "")


# ---- stop loss and target --------------------------------------------


def bracket(ctx):
    ctx.buy("X", 10, I, stop_loss=98, take_profit=110)


def test_stop_loss_exits_at_the_stop_price():
    rows = [(100, 100, 100, 100), (100, 101, 99.5, 100), (100, 100.5, 97, 98), (98, 98, 98, 98)]
    result = run(rows, {0: bracket})
    assert fills(result) == [("BUY", 10, 100.0, ""), ("SELL", 10, 98.0, "stop_loss")]
    trade = result.trades.iloc[0]
    assert trade["exit_reason"] == "stop_loss" and trade["net_pnl"] == pytest.approx(-20.0)


def test_target_exits_at_the_target_price_and_cancels_the_stop():
    rows = [(100, 100, 100, 100), (100, 101, 99.5, 100), (100, 111, 99, 110), (97, 97, 97, 97)]
    result = run(rows, {0: bracket})
    assert fills(result) == [("BUY", 10, 100.0, ""), ("SELL", 10, 110.0, "take_profit")]


def test_when_one_bar_touches_stop_and_target_the_stop_is_assumed_first():
    rows = [(100, 100, 100, 100), (100, 101, 99.5, 100), (100, 111, 97, 105), (105, 105, 105, 105)]
    result = run(rows, {0: bracket})
    assert fills(result)[1] == ("SELL", 10, 98.0, "stop_loss")


def test_stop_can_trigger_on_the_entry_bar_after_an_entry_at_the_open():
    rows = [(100, 100, 100, 100), (100, 101, 97, 99), (99, 99, 99, 99)]
    result = run(rows, {0: bracket})
    assert fills(result) == [("BUY", 10, 100.0, ""), ("SELL", 10, 98.0, "stop_loss")]


def test_target_can_fill_on_the_entry_bar_only_after_an_entry_at_the_open():
    rows = [(100, 100, 100, 100), (100, 111, 99, 110), (110, 110, 110, 110)]
    result = run(rows, {0: bracket})
    assert fills(result)[1] == ("SELL", 10, 110.0, "take_profit")


def stop_entry(ctx):
    ctx.buy("X", 10, I, type=OrderType.STOP, price=103, stop_loss=101, take_profit=104)


def test_entry_inside_a_bar_that_also_touches_the_stop_is_counted_as_stopped_out():
    rows = [(100, 100, 100, 100), (102, 105, 100.5, 104), (104, 104, 104, 104)]
    result = run(rows, {0: stop_entry})
    assert fills(result) == [("BUY", 10, 103.0, ""), ("SELL", 10, 101.0, "stop_loss")]


def test_entry_inside_a_bar_is_not_given_the_target_on_that_same_bar():
    rows = [(100, 100, 100, 100), (102, 105, 101.5, 104), (104, 104.5, 103.5, 104), (90, 90, 90, 90)]
    result = run(rows, {0: stop_entry})
    assert fills(result) == [("BUY", 10, 103.0, ""), ("SELL", 10, 104.0, "take_profit")]
    assert result.fills.iloc[1]["ts"].strftime("%H:%M") == "09:17"


def test_a_manual_exit_at_the_open_beats_the_stop_and_cancels_it():
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (95, 96, 94, 95), (95, 95, 95, 95)]
    result = run(rows, {0: bracket, 1: lambda ctx: ctx.close("X", I)})
    assert fills(result) == [("BUY", 10, 100.0, ""), ("SELL", 10, 95.0, "exit")]
    assert (result.orders["status"] == "PENDING").sum() == 0


# ---- intraday rules --------------------------------------------------


def test_intraday_positions_are_closed_at_square_off_time():
    rows = [(100, 100, 100, 100), (101, 101, 101, 101), (102, 103, 101, 103), (105, 105, 105, 105)]
    result = run(rows, {0: lambda ctx: ctx.buy("X", 10, I)}, start="2025-01-06 15:13")
    assert fills(result) == [("BUY", 10, 101.0, ""), ("SELL", 10, 102.0, "squareoff")]
    assert result.fills.iloc[1]["ts"].strftime("%H:%M") == "15:15"


def test_square_off_is_earlier_while_the_market_closed_at_quarter_past_three():
    # 3 August to 4 December 2026: normal trading in F&O stocks ended at 15:15.
    rows = [(100, 100, 100, 100), (101, 101, 101, 101), (102, 103, 101, 103), (105, 105, 105, 105)]
    result = run(rows, {0: lambda ctx: ctx.buy("X", 10, I)}, start="2026-09-01 15:08")
    assert fills(result) == [("BUY", 10, 101.0, ""), ("SELL", 10, 102.0, "squareoff")]
    assert result.fills.iloc[1]["ts"].strftime("%H:%M") == "15:10"

    # The day before the change and the first day after it use 15:15 again.
    for start in ("2026-07-31 15:08", "2026-12-07 15:08"):
        longer = rows + [(105, 105, 105, 105)] * 3 + [(107, 107, 107, 107)]
        result = run(longer, {0: lambda ctx: ctx.buy("X", 10, I)}, start=start)
        assert result.fills.iloc[1]["ts"].strftime("%H:%M") == "15:15"
        assert result.fills.iloc[1]["tag"] == "squareoff"

    late = run(rows, {2: lambda ctx: ctx.buy("X", 10, I)}, start="2026-09-01 15:08")
    assert late.rejections.iloc[0]["reason"] == "intraday order placed after square-off time"


def test_new_intraday_orders_after_square_off_are_rejected():
    rows = [(100, 100, 100, 100)] * 4
    result = run(rows, {2: lambda ctx: ctx.buy("X", 10, I)}, start="2025-01-06 15:13")
    assert result.fills.empty
    assert result.rejections.iloc[0]["reason"] == "intraday order placed after square-off time"


def test_intraday_position_is_closed_at_day_end_when_data_stops_before_square_off():
    day1 = make_candles([(100, 100, 100, 100), (101, 102, 100, 102)], "2025-01-06 15:10")
    day2 = make_candles([(110, 110, 110, 110)], "2025-01-07 09:15")
    result = run({"X": pd.concat([day1, day2])}, {0: lambda ctx: ctx.buy("X", 10, I)})
    assert fills(result) == [("BUY", 10, 101.0, ""), ("SELL", 10, 102.0, "forced_end_of_day")]
    assert result.fills.iloc[1]["ts"].strftime("%Y-%m-%d %H:%M") == "2025-01-06 15:11"


def test_intraday_orders_expire_at_day_end_but_delivery_orders_persist():
    day1 = make_candles([(100, 100, 100, 100), (100, 100, 100, 100)], "2025-01-06 09:15")
    day2 = make_candles([(100, 106, 100, 105), (105, 105, 105, 105)], "2025-01-07 09:15")
    frames = {"X": pd.concat([day1, day2])}

    def place(product):
        return {0: lambda ctx: ctx.buy("X", 10, product, type=OrderType.STOP, price=104)}

    assert run(frames, place(I)).fills.empty
    assert run(frames, place(I)).orders.iloc[0]["status"] == "EXPIRED"
    assert fills(run(frames, place(D)))[0] == ("BUY", 10, 104.0, "")


def test_intraday_short_profits_when_the_price_falls():
    rows = [(100, 100, 100, 100), (100, 100, 99, 99), (95, 95, 95, 95)]
    result = run(rows, {0: lambda ctx: ctx.sell("X", 10, I)})
    trade = result.trades.iloc[0]
    assert trade["direction"] == "SHORT"
    assert trade["net_pnl"] == pytest.approx(50.0)
    assert result.equity.iloc[-1] == pytest.approx(100_050.0)


def test_selling_more_than_held_intraday_closes_the_long_and_opens_a_short():
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (102, 102, 102, 102), (99, 99, 99, 99)]
    result = run(rows, {0: lambda ctx: ctx.buy("X", 10, I), 1: lambda ctx: ctx.sell("X", 30, I)})
    assert result.trades["direction"].tolist() == ["LONG", "SHORT"]
    assert result.trades["qty"].tolist() == [10, 20]
    assert result.trades["net_pnl"].tolist() == pytest.approx([20.0, 60.0])


# ---- refusals --------------------------------------------------------


def test_delivery_short_selling_is_rejected():
    rows = [(100, 100, 100, 100)] * 3
    result = run(rows, {0: lambda ctx: ctx.sell("X", 10, D)})
    assert result.fills.empty
    assert result.rejections.iloc[0]["reason"] == "cannot short sell for delivery"


def test_orders_beyond_available_funds_are_rejected_unless_leverage_allows():
    rows = [(100, 100, 100, 100)] * 3
    action = {0: lambda ctx: ctx.buy("X", 20, I)}
    refused = run(rows, action, capital=1_000.0)
    assert refused.fills.empty and refused.rejections.iloc[0]["reason"] == "not enough funds"
    allowed = run(rows, action, capital=1_000.0, intraday_leverage=5.0)
    assert fills(allowed)[0] == ("BUY", 20, 100.0, "")


def test_bad_orders_are_rejected_at_submission():
    rows = [(100, 100, 100, 100)] * 3

    def bad(ctx):
        ctx.buy("NOPE", 10, I)
        ctx.buy("X", 0, I)
        ctx.buy("X", 10, I, type=OrderType.STOP)

    result = run(rows, {0: bad})
    assert result.rejections["reason"].tolist() == [
        "unknown symbol",
        "quantity must be a positive whole number",
        "STOP order needs a price",
    ]


# ---- accounting ------------------------------------------------------


def test_costs_are_charged_and_every_rupee_is_accounted_for():
    rng = np.random.default_rng(7)
    closes = 100 + np.cumsum(rng.normal(0, 0.4, 300))
    rows = [(c, c + 0.3, c - 0.3, c) for c in closes]
    actions = {}
    for bar in range(5, 280, 20):
        actions[bar] = lambda ctx: ctx.buy("X", 100, I, stop_loss=ctx.last_close("X") - 1.0)
        actions[bar + 10] = lambda ctx: ctx.close("X", I)
    result = run(rows, actions, costs=CostModel(), slippage=SlippageModel(bps=5))

    assert len(result.trades) >= 10
    assert result.fills["charges"].sum() > 0
    # Costs on the fills equal costs attributed to trades.
    assert result.fills["charges"].sum() == pytest.approx(result.trades["costs"].sum())
    # The change in account value equals the sum of net trade results.
    assert result.equity.iloc[-1] - 100_000.0 == pytest.approx(result.trades["net_pnl"].sum())
    assert (result.trades["gross_pnl"] - result.trades["costs"]).tolist() == pytest.approx(
        result.trades["net_pnl"].tolist()
    )


def test_dp_charge_applies_once_per_scrip_per_day():
    day1 = make_candles([(100, 100, 100, 100)] * 2, "2025-01-06 09:15")
    day2 = make_candles([(100, 100, 100, 100)] * 4, "2025-01-07 09:15")
    frames = {"X": pd.concat([day1, day2])}
    actions = {
        0: lambda ctx: ctx.buy("X", 20, D),
        2: lambda ctx: ctx.sell("X", 10, D),
        3: lambda ctx: ctx.sell("X", 10, D),
    }
    result = run(frames, actions, costs=CostModel())
    sells = result.fills[result.fills["side"] == "SELL"]["charges"].tolist()
    assert len(sells) == 2
    assert sells[0] - sells[1] == pytest.approx(20.0 * 1.18)  # DP charge plus GST, first sell only


def test_equity_is_marked_to_market_each_bar():
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 110, 100, 110), (110, 110, 110, 110)]
    result = run(rows, {0: lambda ctx: ctx.buy("X", 10, D)})
    assert result.equity.tolist() == pytest.approx([100_000, 100_000, 100_100, 100_100])
    assert result.exposure.tolist()[:3] == pytest.approx([0, 1_000, 1_100])


# ---- lookahead -------------------------------------------------------


def trending_daily(n=260, seed=3):
    rng = np.random.default_rng(seed)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, n)))
    rows = [(c * 0.995, c * 1.01, c * 0.985, c) for c in closes]
    index = pd.bdate_range("2024-01-01", periods=n, tz="Asia/Kolkata", name="ts")
    frame = make_candles(rows)
    frame.index = index
    return frame


class Cheater(Strategy):
    """Buys today when tomorrow's close is higher: the classic mistake."""

    def prepare(self, data):
        closes = data.frames["X"]["close"]
        self.tomorrow_up = (closes.shift(-1) > closes).to_dict()

    def on_bar(self, ctx):
        if self.tomorrow_up.get(ctx.now) and ctx.position("X", D) == 0 and not ctx.open_orders("X"):
            ctx.buy("X", 1, D)
        elif not self.tomorrow_up.get(ctx.now) and ctx.position("X", D) > 0:
            ctx.close("X", D)


def test_honest_strategy_passes_the_lookahead_check_at_several_cutoffs():
    data = MarketData({"X": trending_daily(), "Y": trending_daily(seed=11)})
    for position in (120, 180, 230):
        cutoff = data.frames["X"].index[position]
        assert find_lookahead(lambda: SmaCross(10, 30), data, cutoff) == []


def test_strategy_that_reads_the_future_fails_the_lookahead_check():
    frame = trending_daily()
    data = MarketData({"X": frame})
    closes = frame["close"].to_numpy()
    # Cut where the next day closes higher, so the cheat changes that day's order.
    position = next(i for i in range(120, 250) if closes[i + 1] > closes[i] and closes[i] < closes[i - 1])
    assert find_lookahead(Cheater, data, frame.index[position]) != []


def test_history_never_includes_future_bars():
    rows = [(100 + i, 100 + i, 100 + i, 100 + i) for i in range(5)]
    seen = {}

    def look(ctx):
        seen[ctx.now.strftime("%H:%M")] = ctx.history("X").close.tolist()

    run(rows, {0: look, 2: look})
    assert seen == {"09:15": [100.0], "09:17": [100.0, 101.0, 102.0]}


def test_exits_free_their_funds_before_entries_on_the_same_bar():
    # All capital is in one stock. On one bar the strategy sells it and buys another.
    # Symbols are processed alphabetically, so the names put the buy first on purpose.
    flat = [(100, 100, 100, 100)] * 4
    frames = {"AAA_BUY": make_candles(flat), "ZZZ_SELL": make_candles(flat)}

    def rotate(ctx):
        ctx.close("ZZZ_SELL", D)
        ctx.buy("AAA_BUY", 990, D)

    result = run(frames, {0: lambda ctx: ctx.buy("ZZZ_SELL", 990, D), 1: rotate})
    assert result.rejections.empty
    assert [(f.symbol, f.side) for f in result.fills.itertuples()][:3] == [
        ("ZZZ_SELL", "BUY"), ("ZZZ_SELL", "SELL"), ("AAA_BUY", "BUY"),
    ]

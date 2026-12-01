import pytest

from accurate_trader.costs import CostModel, Product, Side, SlippageModel, ZERO_COSTS


def test_intraday_round_trip_on_one_lakh():
    c = CostModel().round_trip(100_000, Product.INTRADAY)
    assert c.brokerage == pytest.approx(40.0)
    assert c.stt == pytest.approx(25.0)  # 0.025% on the sell only
    assert c.exchange == pytest.approx(6.14)
    assert c.stamp_duty == pytest.approx(3.0)  # 0.003% on the buy only
    assert c.dp == 0.0
    assert c.gst == pytest.approx(0.18 * (40.0 + 6.14))
    assert c.total == pytest.approx(82.65, abs=0.01)


def test_delivery_round_trip_on_one_lakh():
    c = CostModel().round_trip(100_000, Product.DELIVERY)
    assert c.stt == pytest.approx(200.0)  # 0.1% on both sides
    assert c.stamp_duty == pytest.approx(15.0)
    assert c.dp == pytest.approx(20.0)
    assert c.gst == pytest.approx(0.18 * (40.0 + 6.14 + 20.0))
    assert c.total == pytest.approx(293.25, abs=0.01)


def test_intraday_brokerage_is_the_lower_of_flat_and_percentage():
    model = CostModel()
    small = model.charges(Side.BUY, 10, 100.0, Product.INTRADAY)  # value 1,000
    assert small.brokerage == pytest.approx(1.0)  # 0.1% of 1,000
    large = model.charges(Side.BUY, 1000, 100.0, Product.INTRADAY)  # value 1,00,000
    assert large.brokerage == pytest.approx(20.0)


def test_delivery_brokerage_is_flat_even_for_small_orders():
    assert CostModel().charges(Side.BUY, 1, 100.0, Product.DELIVERY).brokerage == 20.0


def test_small_positions_cost_proportionally_more():
    model = CostModel()
    small = model.round_trip(25_000, Product.INTRADAY).total / 25_000
    large = model.round_trip(100_000, Product.INTRADAY).total / 100_000
    assert small == pytest.approx(0.00224, abs=0.00001)
    assert small > 2 * large


def test_dp_charge_only_on_delivery_sells_and_can_be_waived():
    model = CostModel()
    assert model.charges(Side.BUY, 10, 500.0, Product.DELIVERY).dp == 0.0
    assert model.charges(Side.SELL, 10, 500.0, Product.DELIVERY).dp == 20.0
    assert model.charges(Side.SELL, 10, 500.0, Product.DELIVERY, dp_applies=False).dp == 0.0
    assert model.charges(Side.SELL, 10, 500.0, Product.INTRADAY).dp == 0.0


def test_zero_cost_model_charges_nothing():
    assert ZERO_COSTS.round_trip(100_000, Product.DELIVERY).total == 0.0


def test_slippage_always_moves_against_the_trader():
    slip = SlippageModel(bps=10)
    assert slip.apply(Side.BUY, 100.0) == pytest.approx(100.10)
    assert slip.apply(Side.SELL, 100.0) == pytest.approx(99.90)


def test_quantity_must_be_positive():
    with pytest.raises(ValueError):
        CostModel().charges(Side.BUY, 0, 100.0, Product.INTRADAY)

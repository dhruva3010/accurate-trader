"""Indian equity trading charges and slippage.

Default rates are Upstox's published charges for NSE equity, read from
https://upstox.com/brokerage-charges/ on 2 December 2026. Rates change, so
confirm them against a contract note before trusting small edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Product(str, Enum):
    """How a position is carried. It decides which charges apply."""

    INTRADAY = "I"  # opened and closed the same day
    DELIVERY = "D"  # may be held overnight


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class Charges:
    brokerage: float = 0.0
    stt: float = 0.0
    exchange: float = 0.0
    sebi: float = 0.0
    stamp_duty: float = 0.0
    dp: float = 0.0
    gst: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.brokerage
            + self.stt
            + self.exchange
            + self.sebi
            + self.stamp_duty
            + self.dp
            + self.gst
        )

    def __add__(self, other: "Charges") -> "Charges":
        return Charges(
            self.brokerage + other.brokerage,
            self.stt + other.stt,
            self.exchange + other.exchange,
            self.sebi + other.sebi,
            self.stamp_duty + other.stamp_duty,
            self.dp + other.dp,
            self.gst + other.gst,
        )


@dataclass(frozen=True)
class CostModel:
    """Charges for one executed order. All rates are fractions of traded value."""

    brokerage_flat: float = 20.0  # rupees per executed order
    intraday_brokerage_rate: float = 0.001  # intraday pays the lower of flat and 0.1%
    stt_intraday_sell: float = 0.00025  # 0.025% on the sell side
    stt_delivery: float = 0.001  # 0.1% on buy and sell
    exchange_rate: float = 0.0000307  # NSE transaction charge, 0.00307% both sides
    sebi_rate: float = 10 / 1e7  # 10 rupees per crore
    stamp_intraday_buy: float = 0.00003  # 0.003% on the buy side
    stamp_delivery_buy: float = 0.00015  # 0.015% on the buy side
    dp_charge: float = 20.0  # per scrip per day, delivery sells only
    gst_rate: float = 0.18  # on brokerage, exchange charge and DP charge

    def charges(
        self,
        side: Side,
        qty: int,
        price: float,
        product: Product,
        *,
        dp_applies: bool = True,
    ) -> Charges:
        """Charges for one order.

        ``dp_applies`` should be False for a second delivery sell of the same
        scrip on the same day, because the DP charge is per scrip per day.
        """
        if qty <= 0:
            raise ValueError("qty must be positive")
        value = qty * price
        intraday = product is Product.INTRADAY
        buy = side is Side.BUY

        if intraday:
            brokerage = min(self.brokerage_flat, value * self.intraday_brokerage_rate)
            stt = 0.0 if buy else value * self.stt_intraday_sell
            stamp = value * self.stamp_intraday_buy if buy else 0.0
            dp = 0.0
        else:
            brokerage = self.brokerage_flat
            stt = value * self.stt_delivery
            stamp = value * self.stamp_delivery_buy if buy else 0.0
            dp = self.dp_charge if (not buy and dp_applies) else 0.0

        exchange = value * self.exchange_rate
        sebi = value * self.sebi_rate
        gst = self.gst_rate * (brokerage + exchange + dp)
        return Charges(brokerage, stt, exchange, sebi, stamp, dp, gst)

    def round_trip(self, value: float, product: Product) -> Charges:
        """Charges for buying then selling ``value`` rupees of one stock at one price."""
        buy = self.charges(Side.BUY, 1, value, product)
        sell = self.charges(Side.SELL, 1, value, product)
        return buy + sell


#: A model with no charges at all, for tests and for measuring gross results.
ZERO_COSTS = CostModel(
    brokerage_flat=0.0,
    intraday_brokerage_rate=0.0,
    stt_intraday_sell=0.0,
    stt_delivery=0.0,
    exchange_rate=0.0,
    sebi_rate=0.0,
    stamp_intraday_buy=0.0,
    stamp_delivery_buy=0.0,
    dp_charge=0.0,
    gst_rate=0.0,
)


@dataclass(frozen=True)
class SlippageModel:
    """Moves every market and stop fill against the trader by a fixed fraction.

    Limit orders are not slipped: they fill at their limit price or better.
    The default of 5 basis points per side is an assumption for liquid large
    caps, to be recalibrated from paper trading fills.
    """

    bps: float = 5.0

    def apply(self, side: Side, price: float) -> float:
        shift = price * self.bps / 1e4
        return price + shift if side is Side.BUY else price - shift

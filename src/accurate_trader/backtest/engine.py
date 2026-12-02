"""Event-driven backtester.

How time works, which is what keeps results honest:

* The strategy is called once per bar, after that bar has closed, and can
  only read bars up to and including it.
* An order placed on bar N can first fill on bar N+1. Market orders fill at
  that bar's open. Stop and limit orders fill when a later bar trades
  through their price, or at the open if the bar gaps past it.
* When one bar could have hit both a stop loss and a profit target, the stop
  is assumed to have come first. When an entry fills inside a bar and that
  bar also touches the entry's stop loss, the trade is assumed stopped out.
  Both choices are pessimistic on purpose.
* Every fill pays the configured charges and slippage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, time
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..costs import CostModel, Product, Side, SlippageModel
from ..models import MARKET_TZ
from .market import Bars, MarketData, day_number, time_of_day_ns, to_timestamp

if TYPE_CHECKING:
    from ..strategies.base import Strategy


def _time_ns(at: time) -> int:
    return (at.hour * 3600 + at.minute * 60 + at.second) * 10**9


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


@dataclass
class Order:
    id: int
    symbol: str
    side: Side
    qty: int
    type: OrderType
    product: Product
    price: float | None
    created_step: int
    created_ts: int
    tag: str = ""
    stop_loss: float | None = None
    take_profit: float | None = None
    good_till_cancelled: bool = False
    reduce_only: bool = False
    parent_id: int | None = None
    #: "strategy" for orders the strategy placed, "engine" for stop-loss and
    #: target orders attached to an entry and for forced closes.
    origin: str = "strategy"
    status: OrderStatus = OrderStatus.PENDING
    reason: str = ""


@dataclass
class Position:
    symbol: str
    product: Product
    qty: int  # negative when short
    avg_price: float
    entry_ts: int
    entry_step: int
    tag: str
    direction: int = 1  # +1 long, -1 short
    peak_qty: int = 0
    entry_qty: int = 0
    entry_value: float = 0.0
    exit_value: float = 0.0
    exit_qty: int = 0
    gross_pnl: float = 0.0
    costs: float = 0.0


#: Date ranges when intraday positions must be closed earlier than usual.
#: From 3 August to 4 December 2026 normal trading in F&O stocks ended at 15:15
#: and a closing auction followed, so there was nothing to trade against at 15:15.
#: From 7 December 2026 normal trading runs to 15:30 again.
DEFAULT_SQUAREOFF_EXCEPTIONS = ((date(2026, 8, 3), date(2026, 12, 4), time(15, 10)),)


@dataclass(frozen=True)
class EngineConfig:
    capital: float = 500_000.0
    costs: CostModel = field(default_factory=CostModel)
    slippage: SlippageModel = field(default_factory=SlippageModel)
    #: Intraday exposure allowed per rupee of equity. 1.0 means no leverage.
    intraday_leverage: float = 1.0
    #: Intraday positions are closed at the first bar starting at or after this time.
    squareoff: time = time(15, 15)
    #: (first day, last day, time) ranges that replace ``squareoff`` on those days.
    squareoff_exceptions: tuple[tuple[date, date, time], ...] = DEFAULT_SQUAREOFF_EXCEPTIONS
    allow_intraday_short: bool = True
    #: Close whatever is still open on the last bar so every trade is counted.
    close_at_end: bool = True
    #: The first day the account exists. Earlier bars are only history that the
    #: strategy can read, so indicators are warm on the first day of trading.
    trade_from: date | None = None


@dataclass
class BacktestResult:
    config: EngineConfig
    equity: pd.Series  # account value after each bar
    exposure: pd.Series  # gross position value after each bar
    trades: pd.DataFrame  # one row per completed round trip
    fills: pd.DataFrame  # one row per executed order
    orders: pd.DataFrame  # every order placed, filled or not
    rejections: pd.DataFrame  # orders the engine refused, with the reason
    #: What is still held after the last bar. Empty unless ``close_at_end`` is off.
    positions: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=POSITION_COLUMNS))

    def metrics(self, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> dict:
        """Metrics for the whole run, or for the part from ``start`` up to ``end``."""
        from .metrics import compute_metrics

        return compute_metrics(self, start, end)


class Context:
    """What a strategy can see and do on each bar."""

    def __init__(self, engine: "Backtester") -> None:
        self._e = engine

    # ---- reading -----------------------------------------------------

    @property
    def now(self) -> pd.Timestamp:
        """Start time of the bar that has just closed."""
        return to_timestamp(self._e.now_ts)

    @property
    def now_ns(self) -> int:
        return self._e.now_ts

    @property
    def cash(self) -> float:
        return self._e.cash

    @property
    def config(self) -> "EngineConfig":
        return self._e.config

    @property
    def equity(self) -> float:
        return self._e.equity()

    @property
    def symbols(self) -> list[str]:
        return self._e.data.symbols

    def position(self, symbol: str, product: Product = Product.DELIVERY) -> int:
        """Signed quantity held: positive long, negative short, zero flat."""
        pos = self._e.positions.get((symbol, product))
        return pos.qty if pos else 0

    def positions(self) -> dict[tuple[str, Product], int]:
        return {key: pos.qty for key, pos in self._e.positions.items()}

    def history(self, symbol: str, n: int | None = None) -> Bars:
        """Closed bars for ``symbol`` up to now, oldest first. Never the future."""
        bars = self._e.data.bars(symbol)
        return bars.upto(bars.count_through(self._e.now_ts), n)

    def last_close(self, symbol: str) -> float | None:
        bars = self._e.data.bars(symbol)
        end = bars.count_through(self._e.now_ts)
        return float(bars.close[end - 1]) if end else None

    def open_orders(self, symbol: str | None = None) -> list[Order]:
        if symbol is not None:
            return list(self._e.pending.get(symbol, []))
        return [o for orders in self._e.pending.values() for o in orders]

    # ---- acting ------------------------------------------------------

    def buy(self, symbol: str, qty: int, product: Product = Product.DELIVERY, **kwargs) -> Order:
        return self._e.submit(symbol, Side.BUY, qty, product, **kwargs)

    def sell(self, symbol: str, qty: int, product: Product = Product.DELIVERY, **kwargs) -> Order:
        return self._e.submit(symbol, Side.SELL, qty, product, **kwargs)

    def close(self, symbol: str, product: Product = Product.DELIVERY, tag: str = "exit") -> Order | None:
        """Send a market order that flattens the position, if there is one."""
        qty = self.position(symbol, product)
        if qty == 0:
            return None
        side = Side.SELL if qty > 0 else Side.BUY
        return self._e.submit(symbol, side, abs(qty), product, tag=tag, reduce_only=True)

    def cancel(self, order: Order) -> None:
        self._e.cancel(order, "cancelled by strategy")

    def cancel_all(self, symbol: str | None = None) -> None:
        for order in self.open_orders(symbol):
            self._e.cancel(order, "cancelled by strategy")


class Backtester:
    def __init__(
        self, data: MarketData, strategy: "Strategy", config: EngineConfig | None = None
    ) -> None:
        self.data = data
        self.strategy = strategy
        self.config = config or EngineConfig()
        self.cash = self.config.capital
        self.positions: dict[tuple[str, Product], Position] = {}
        self.pending: dict[str, list[Order]] = {}
        self.last_price: dict[str, float] = {}
        self.last_bar_ts: dict[str, int] = {}
        self.now_ts = 0
        self.step = -1
        self._next_id = 1
        self._orders: dict[int, Order] = {}
        self._fills: list[dict] = []
        self._trades: list[dict] = []
        self._rejections: list[dict] = []
        self._dp_charged: set[str] = set()
        self._squareoff_ns = _time_ns(self.config.squareoff)
        epoch = date(1970, 1, 1).toordinal()
        self._squareoff_exceptions = [
            (first.toordinal() - epoch, last.toordinal() - epoch, _time_ns(at))
            for first, last, at in self.config.squareoff_exceptions
        ]
        self._squareoff_day: tuple[int, int] = (-1, self._squareoff_ns)

    # ---- public ------------------------------------------------------

    def run(self) -> BacktestResult:
        timeline = self.data.timeline
        if self.config.trade_from is not None:
            opening = pd.Timestamp(self.config.trade_from, tz=MARKET_TZ).value
            timeline = timeline[np.searchsorted(timeline, opening):]
        equity = np.empty(len(timeline))
        exposure = np.empty(len(timeline))
        ctx = Context(self)
        self.strategy.prepare(self.data)

        current_day = None
        for step, ts in enumerate(timeline):
            ts = int(ts)
            day = day_number(ts)
            if current_day is not None and day != current_day:
                self._end_day()
            current_day = day
            self.step, self.now_ts = step, ts

            bars_now = []
            for symbol in sorted(self._active_symbols()):
                bars = self.data.bars(symbol)
                i = bars.index_of(ts)
                if i >= 0:
                    bars_now.append(
                        (symbol, float(bars.open[i]), float(bars.high[i]),
                         float(bars.low[i]), float(bars.close[i]))
                    )
            # Everything that happens at the open comes first, across all symbols, so
            # that square-offs and market exits free their funds before entries are tried.
            for symbol, o, _, _, _ in bars_now:
                self._open_bar(symbol, ts, o)
            for symbol, o, h, l, _ in bars_now:
                self._process_bar(symbol, ts, o, h, l)
            for symbol, _, _, _, c in bars_now:
                self.last_price[symbol] = c
            self._mark_prices(ts)
            equity[step] = self.equity()
            exposure[step] = self._gross_exposure()
            self.strategy.on_bar(ctx)

        self._end_day()
        if self.config.close_at_end:
            self._close_everything("end_of_test")
            if len(timeline):
                equity[-1] = self.equity()
                exposure[-1] = self._gross_exposure()

        index = pd.DatetimeIndex(timeline, tz="UTC", name="ts").tz_convert("Asia/Kolkata")
        return BacktestResult(
            config=self.config,
            equity=pd.Series(equity, index=index, name="equity"),
            exposure=pd.Series(exposure, index=index, name="exposure"),
            trades=pd.DataFrame(self._trades, columns=TRADE_COLUMNS),
            fills=pd.DataFrame(self._fills, columns=FILL_COLUMNS),
            orders=self._orders_frame(),
            rejections=pd.DataFrame(self._rejections, columns=REJECTION_COLUMNS),
            positions=self._positions_frame(),
        )

    def equity(self) -> float:
        value = self.cash
        for (symbol, _), pos in self.positions.items():
            value += pos.qty * self.last_price.get(symbol, pos.avg_price)
        return value

    def submit(
        self,
        symbol: str,
        side: Side,
        qty: int,
        product: Product,
        *,
        type: OrderType = OrderType.MARKET,
        price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        tag: str = "",
        good_till_cancelled: bool | None = None,
        reduce_only: bool = False,
        parent_id: int | None = None,
        origin: str = "strategy",
    ) -> Order:
        order = Order(
            id=self._next_id,
            symbol=symbol,
            side=side,
            qty=int(qty),
            type=type,
            product=product,
            price=price,
            created_step=self.step,
            created_ts=self.now_ts,
            tag=tag,
            stop_loss=stop_loss,
            take_profit=take_profit,
            good_till_cancelled=(
                product is Product.DELIVERY if good_till_cancelled is None else good_till_cancelled
            ),
            reduce_only=reduce_only,
            parent_id=parent_id,
            origin=origin,
        )
        self._next_id += 1
        self._orders[order.id] = order

        problem = self._submission_problem(order)
        if problem:
            self._reject(order, problem)
            return order
        self.pending.setdefault(symbol, []).append(order)
        return order

    def cancel(self, order: Order, reason: str, status: OrderStatus = OrderStatus.CANCELLED) -> None:
        if order.status is not OrderStatus.PENDING:
            return
        order.status, order.reason = status, reason
        queue = self.pending.get(order.symbol)
        if queue and order in queue:
            queue.remove(order)
            if not queue:
                del self.pending[order.symbol]

    # ---- order checks ------------------------------------------------

    def _submission_problem(self, order: Order) -> str:
        if order.symbol not in self.data:
            return "unknown symbol"
        if order.qty <= 0:
            return "quantity must be a positive whole number"
        if order.type is not OrderType.MARKET and (order.price is None or order.price <= 0):
            return f"{order.type.value} order needs a price"
        if (
            order.product is Product.INTRADAY
            and not order.reduce_only
            and time_of_day_ns(self.now_ts) >= self._squareoff_at(self.now_ts)
        ):
            return "intraday order placed after square-off time"
        return ""

    def _squareoff_at(self, ts: int) -> int:
        """Square-off time on the day of ``ts``, as nanoseconds since local midnight."""
        day = day_number(ts)
        if self._squareoff_day[0] != day:
            at = self._squareoff_ns
            for first, last, exception in self._squareoff_exceptions:
                if first <= day <= last:
                    at = exception
            self._squareoff_day = (day, at)
        return self._squareoff_day[1]

    def _reject(self, order: Order, reason: str) -> None:
        self.cancel(order, reason, OrderStatus.REJECTED)
        order.status, order.reason = OrderStatus.REJECTED, reason
        self._rejections.append(
            {
                "ts": to_timestamp(self.now_ts),
                "order_id": order.id,
                "symbol": order.symbol,
                "side": order.side.value,
                "qty": order.qty,
                "product": order.product.value,
                "tag": order.tag,
                "reason": reason,
            }
        )

    # ---- bar processing ----------------------------------------------

    def _active_symbols(self) -> set[str]:
        return set(self.pending) | {symbol for symbol, _ in self.positions}

    def _mark_prices(self, ts: int) -> None:
        for symbol, _ in self.positions:
            bars = self.data.bars(symbol)
            end = bars.count_through(ts)
            if end:
                self.last_price[symbol] = float(bars.close[end - 1])

    def _open_bar(self, symbol: str, ts: int, o: float) -> None:
        """Square-off and market exits, which all happen at the bar's open."""
        self.last_bar_ts[symbol] = ts
        self.last_price[symbol] = o

        if time_of_day_ns(ts) >= self._squareoff_at(ts):
            for order in list(self.pending.get(symbol, [])):
                if order.product is Product.INTRADAY:
                    self.cancel(order, "square-off")
            if (symbol, Product.INTRADAY) in self.positions:
                self._flatten(symbol, Product.INTRADAY, o, ts, "squareoff")

        for order in list(self.pending.get(symbol, [])):
            if order.created_step >= self.step or order.type is not OrderType.MARKET:
                continue
            pos = self.positions.get((symbol, order.product))
            if pos is not None and (pos.qty > 0) == (order.side is Side.SELL):
                self._execute(order, o, ts)

    def _process_bar(self, symbol: str, ts: int, o: float, h: float, l: float) -> None:
        # Orders placed on earlier bars, in the order a real session would hit them:
        # opens first, then protective stops, then entries, then profit targets.
        eligible = [x for x in self.pending.get(symbol, []) if x.created_step < self.step]
        eligible.sort(key=lambda x: (_priority(x), x.id))
        for order in eligible:
            if order.status is not OrderStatus.PENDING:
                continue
            raw = _trigger_price(order, o, h, l)
            if raw is None:
                continue
            opened = self._execute(order, raw, ts)
            if opened:
                self._check_children_on_entry_bar(order, raw, o, h, l, ts)

    def _check_children_on_entry_bar(
        self, entry: Order, entry_raw: float, o: float, h: float, l: float, ts: int
    ) -> None:
        children = [
            x for x in self.pending.get(entry.symbol, [])
            if x.parent_id == entry.id and x.status is OrderStatus.PENDING
        ]
        filled_at_open = entry_raw == o
        stop = next((x for x in children if x.type is OrderType.STOP), None)
        target = next((x for x in children if x.type is OrderType.LIMIT), None)

        if stop is not None:
            if stop.side is Side.SELL and l <= stop.price:
                self._execute(stop, min(stop.price, entry_raw), ts)
                return
            if stop.side is Side.BUY and h >= stop.price:
                self._execute(stop, max(stop.price, entry_raw), ts)
                return
        # A target is only granted on the entry bar when the entry was at the open,
        # because only then is it certain the rest of the bar came after the entry.
        if target is not None and filled_at_open:
            if target.side is Side.SELL and h >= target.price:
                self._execute(target, max(target.price, entry_raw), ts)
            elif target.side is Side.BUY and l <= target.price:
                self._execute(target, min(target.price, entry_raw), ts)

    # ---- execution ---------------------------------------------------

    def _execute(self, order: Order, raw_price: float, ts: int) -> bool:
        """Fill ``order``. Returns True when the fill opened or added to a position."""
        key = (order.symbol, order.product)
        pos = self.positions.get(key)
        held = pos.qty if pos else 0
        qty = order.qty

        if order.reduce_only:
            closes = (held > 0 and order.side is Side.SELL) or (held < 0 and order.side is Side.BUY)
            if not closes:
                self.cancel(order, "no position left to reduce")
                return False
            qty = min(qty, abs(held))

        price = raw_price
        if order.type is not OrderType.LIMIT:
            price = self.config.slippage.apply(order.side, raw_price)

        delta = qty if order.side is Side.BUY else -qty
        if held and (held > 0) != (delta > 0):
            close_qty = min(abs(delta), abs(held))
        else:
            close_qty = 0
        open_qty = qty - close_qty
        new_qty = held + delta

        if new_qty < 0 and order.product is Product.DELIVERY:
            self._reject(order, "cannot short sell for delivery")
            return False
        if new_qty < 0 and not self.config.allow_intraday_short:
            self._reject(order, "intraday short selling is disabled")
            return False

        dp_applies = (
            order.product is Product.DELIVERY
            and order.side is Side.SELL
            and order.symbol not in self._dp_charged
        )
        charges = self.config.costs.charges(
            order.side, qty, price, order.product, dp_applies=dp_applies
        )

        if open_qty and not self._can_afford(order, open_qty, close_qty, price, charges.total):
            self._reject(order, "not enough funds")
            return False

        # From here the fill is certain.
        if dp_applies:
            self._dp_charged.add(order.symbol)
        self.cash -= delta * price + charges.total
        self.last_price[order.symbol] = raw_price
        order.status = OrderStatus.FILLED
        queue = self.pending.get(order.symbol)
        if queue and order in queue:
            queue.remove(order)
            if not queue:
                del self.pending[order.symbol]
        self._fills.append(
            {
                "ts": to_timestamp(ts),
                "order_id": order.id,
                "symbol": order.symbol,
                "side": order.side.value,
                "qty": qty,
                "price": price,
                "product": order.product.value,
                "type": order.type.value,
                "tag": order.tag,
                "charges": charges.total,
            }
        )

        close_cost = charges.total * close_qty / qty
        open_cost = charges.total - close_cost

        if close_qty:
            direction = 1 if held > 0 else -1
            pos.gross_pnl += close_qty * (price - pos.avg_price) * direction
            pos.costs += close_cost
            pos.exit_value += close_qty * price
            pos.exit_qty += close_qty
            pos.qty -= close_qty * direction
            if pos.qty == 0:
                self._record_trade(pos, ts, order.tag)
                del self.positions[key]
                pos = None
                for other in list(self.pending.get(order.symbol, [])):
                    if other.reduce_only and other.product is order.product:
                        self.cancel(other, "position closed")

        if open_qty:
            direction = 1 if delta > 0 else -1
            if pos is None:
                pos = Position(
                    symbol=order.symbol,
                    product=order.product,
                    qty=0,
                    avg_price=0.0,
                    entry_ts=ts,
                    entry_step=self.step,
                    tag=order.tag,
                    direction=direction,
                )
                self.positions[key] = pos
            total = abs(pos.qty) + open_qty
            pos.avg_price = (abs(pos.qty) * pos.avg_price + open_qty * price) / total
            pos.qty += open_qty * direction
            pos.peak_qty = max(pos.peak_qty, abs(pos.qty))
            pos.entry_qty += open_qty
            pos.entry_value += open_qty * price
            pos.costs += open_cost
            self._attach_children(order, open_qty)
        return open_qty > 0

    def _can_afford(
        self, order: Order, open_qty: int, close_qty: int, price: float, charges: float
    ) -> bool:
        """Margin check: delivery value plus intraday value over leverage must fit in equity."""
        delivery = intraday = 0.0
        for (symbol, product), pos in self.positions.items():
            qty = abs(pos.qty)
            if symbol == order.symbol and product is order.product:
                qty -= close_qty
            value = qty * self.last_price.get(symbol, pos.avg_price)
            if product is Product.DELIVERY:
                delivery += value
            else:
                intraday += value
        added = open_qty * price
        if order.product is Product.DELIVERY:
            delivery += added
        else:
            intraday += added
        needed = delivery + intraday / self.config.intraday_leverage
        return needed <= self.equity() - charges + 1e-9

    def _attach_children(self, entry: Order, qty: int) -> None:
        exit_side = Side.SELL if entry.side is Side.BUY else Side.BUY
        common = dict(
            reduce_only=True,
            parent_id=entry.id,
            good_till_cancelled=entry.product is Product.DELIVERY,
            origin="engine",
        )
        if entry.stop_loss is not None:
            self.submit(
                entry.symbol, exit_side, qty, entry.product,
                type=OrderType.STOP, price=entry.stop_loss, tag="stop_loss", **common,
            )
        if entry.take_profit is not None:
            self.submit(
                entry.symbol, exit_side, qty, entry.product,
                type=OrderType.LIMIT, price=entry.take_profit, tag="take_profit", **common,
            )

    def _flatten(self, symbol: str, product: Product, raw_price: float, ts: int, tag: str) -> None:
        pos = self.positions.get((symbol, product))
        if pos is None:
            return
        side = Side.SELL if pos.qty > 0 else Side.BUY
        order = Order(
            id=self._next_id,
            symbol=symbol,
            side=side,
            qty=abs(pos.qty),
            type=OrderType.MARKET,
            product=product,
            price=None,
            created_step=self.step,
            created_ts=ts,
            tag=tag,
            reduce_only=True,
            origin="engine",
        )
        self._next_id += 1
        self._orders[order.id] = order
        self._execute(order, raw_price, ts)

    def _record_trade(self, pos: Position, exit_ts: int, exit_reason: str) -> None:
        net = pos.gross_pnl - pos.costs
        self._trades.append(
            {
                "symbol": pos.symbol,
                "product": pos.product.value,
                "direction": "LONG" if pos.direction > 0 else "SHORT",
                "qty": pos.peak_qty,
                "entry_ts": to_timestamp(pos.entry_ts),
                "exit_ts": to_timestamp(exit_ts),
                "entry_price": pos.entry_value / pos.entry_qty,
                "exit_price": pos.exit_value / pos.exit_qty,
                "entry_value": pos.entry_value,
                "gross_pnl": pos.gross_pnl,
                "costs": pos.costs,
                "net_pnl": net,
                "return_pct": 100.0 * net / pos.entry_value if pos.entry_value else 0.0,
                "bars_held": self.step - pos.entry_step,
                "entry_tag": pos.tag,
                "exit_reason": exit_reason,
            }
        )

    # ---- day and test boundaries -------------------------------------

    def _end_day(self) -> None:
        for orders in list(self.pending.values()):
            for order in list(orders):
                if not order.good_till_cancelled:
                    self.cancel(order, "end of day", OrderStatus.EXPIRED)
        # An intraday position still open here means the data had no bar at or after
        # square-off time. Close it at the last price seen rather than carry it.
        for symbol, product in list(self.positions):
            if product is Product.INTRADAY:
                self._flatten(
                    symbol, product, self.last_price[symbol],
                    self.last_bar_ts.get(symbol, self.now_ts), "forced_end_of_day",
                )
        self._dp_charged.clear()

    def _close_everything(self, tag: str) -> None:
        for orders in list(self.pending.values()):
            for order in list(orders):
                self.cancel(order, tag)
        for symbol, product in list(self.positions):
            self._flatten(
                symbol, product, self.last_price[symbol],
                self.last_bar_ts.get(symbol, self.now_ts), tag,
            )

    def _orders_frame(self) -> pd.DataFrame:
        rows = [
            {
                "id": o.id,
                "created_ts": to_timestamp(o.created_ts),
                "symbol": o.symbol,
                "side": o.side.value,
                "qty": o.qty,
                "type": o.type.value,
                "price": o.price,
                "product": o.product.value,
                "tag": o.tag,
                "stop_loss": o.stop_loss,
                "take_profit": o.take_profit,
                "origin": o.origin,
                "status": o.status.value,
                "reason": o.reason,
            }
            for o in self._orders.values()
        ]
        return pd.DataFrame(rows, columns=ORDER_COLUMNS)

    def _positions_frame(self) -> pd.DataFrame:
        rows = []
        for (symbol, product), pos in sorted(self.positions.items(), key=lambda kv: kv[0][0]):
            price = self.last_price.get(symbol, pos.avg_price)
            rows.append(
                {
                    "symbol": symbol,
                    "product": product.value,
                    "qty": pos.qty,
                    "avg_price": pos.avg_price,
                    "last_price": price,
                    "value": pos.qty * price,
                    "entry_ts": to_timestamp(pos.entry_ts),
                }
            )
        return pd.DataFrame(rows, columns=POSITION_COLUMNS)

    def _gross_exposure(self) -> float:
        return sum(
            abs(pos.qty) * self.last_price.get(symbol, pos.avg_price)
            for (symbol, _), pos in self.positions.items()
        )


def _priority(order: Order) -> int:
    if order.type is OrderType.MARKET:
        return 0
    if order.reduce_only and order.type is OrderType.STOP:
        return 1
    if not order.reduce_only:
        return 2
    return 3


def _trigger_price(order: Order, o: float, h: float, l: float) -> float | None:
    """The price this bar would fill the order at before slippage, or None."""
    if order.type is OrderType.MARKET:
        return o
    p = order.price
    buy = order.side is Side.BUY
    if order.type is OrderType.STOP:
        if buy:
            return o if o >= p else (p if h >= p else None)
        return o if o <= p else (p if l <= p else None)
    # LIMIT
    if buy:
        return o if o <= p else (p if l <= p else None)
    return o if o >= p else (p if h >= p else None)


TRADE_COLUMNS = [
    "symbol", "product", "direction", "qty", "entry_ts", "exit_ts", "entry_price",
    "exit_price", "entry_value", "gross_pnl", "costs", "net_pnl", "return_pct",
    "bars_held", "entry_tag", "exit_reason",
]
FILL_COLUMNS = [
    "ts", "order_id", "symbol", "side", "qty", "price", "product", "type", "tag", "charges",
]
ORDER_COLUMNS = [
    "id", "created_ts", "symbol", "side", "qty", "type", "price", "product", "tag",
    "stop_loss", "take_profit", "origin", "status", "reason",
]
POSITION_COLUMNS = ["symbol", "product", "qty", "avg_price", "last_price", "value", "entry_ts"]
REJECTION_COLUMNS = ["ts", "order_id", "symbol", "side", "qty", "product", "tag", "reason"]


def run_backtest(
    data: MarketData, strategy: "Strategy", config: EngineConfig | None = None
) -> BacktestResult:
    return Backtester(data, strategy, config).run()

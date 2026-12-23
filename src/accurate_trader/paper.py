"""Paper trading: run a strategy forward on real candles. No order is ever sent.

A paper account is a folder. ``account.json`` fixes the rules on the day the
account is opened: strategy, settings, symbols, capital and opening date.
Each ``step`` then replays those rules on the candles stored so far, with the
same engine the backtests use, and writes what the account holds, what it
filled and which orders it wants at the next session's open.

Replaying is simple and exact, but on its own it would let later data rewrite
the past. Upstox adjusts a stock's whole price history after a split or bonus,
and revises some closing prices overnight, so the same rules run on today's
candles can pick different orders for a day that is long gone. Three things
prevent that:

* ``orders.csv`` is a journal. An order is written there, with the time, the
  first time a step produces it, and is never changed afterwards. A fill only
  counts as on time if its order was in the journal before that session
  opened.
* The journal is the record of the past. ``state.json`` holds the last day
  the journal covers. For every day up to it, a step places the journal's
  orders and nothing else; the strategy still runs on those days, but only so
  that what it would do now can be compared with what was published. Any
  disagreement is reported as a note and changes nothing. A journal quantity
  is scaled when the stock's prices have since been adjusted for a split or
  bonus, so 9 shares bought before a 20-for-1 split are held as 180.
* A step only uses days for which nearly every watched symbol has a candle.
  Upstox publishes a day's candles symbol by symbol, and ranking stocks on a
  half-published day would give orders that change once the rest arrives.

Journal orders are replayed as delivery orders at the market, which is all
the strategies run on paper so far use.

Slippage is measured, not assumed: when 1-minute candles for a fill's day are
stored, the fill's opening price is compared with what traded in the first
minute and the first five minutes after the open.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date, time
from pathlib import Path
from statistics import median
from typing import Callable

import pandas as pd

from .backtest import EngineConfig, MarketData, run_backtest
from .costs import Product, SlippageModel
from .models import MARKET_TZ
from .strategies import REGISTRY
from .strategies.base import Strategy

ACCOUNT_FILE = "account.json"
JOURNAL_FILE = "orders.csv"
JOURNAL_COLUMNS = ["published_at", "signal_date", "symbol", "side", "qty", "reference_price"]
STATE_FILE = "state.json"
SESSION_OPEN = time(9, 15)

#: A journal order's quantity is scaled only when the stock's close on the
#: signal day now differs from the published one by more than this share.
#: Overnight revisions of a close are far smaller; splits and bonuses are larger.
ADJUSTMENT_BAND = 0.03

#: A day counts as complete when it has at least this share of the candles a
#: normal recent day has.
COMPLETE_SHARE = 0.98
#: How many of the most traded symbols are kept fresh every day.
WATCH_SIZE = 400
TURNOVER_DAYS = 126


@dataclass(frozen=True)
class Account:
    name: str
    strategy: str
    params: dict
    symbols: list[str]
    capital: float
    slippage_bps: float
    trade_from: date
    benchmark: str | None = None
    created_at: str = ""

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ACCOUNT_FILE
        if path.exists():
            raise FileExistsError(
                f"{path} already exists. A paper account's rules are fixed when it is opened; "
                "open a new account in another folder instead."
            )
        data = asdict(self) | {"trade_from": self.trade_from.isoformat()}
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "Account":
        path = folder / ACCOUNT_FILE
        if not path.exists():
            raise FileNotFoundError(f"No paper account in {folder}. Run `at paper-start` first.")
        data = json.loads(path.read_text(encoding="utf-8"))
        data["trade_from"] = date.fromisoformat(data["trade_from"])
        return cls(**data)


@dataclass
class StepResult:
    account: Account
    data_through: date | None
    skipped_days: list[date]  # newer days left out because their candles are incomplete
    equity: float
    cash: float
    return_pct: float
    benchmark_return_pct: float | None
    positions: pd.DataFrame
    next_orders: pd.DataFrame  # orders waiting for the next session's open
    fills: pd.DataFrame
    new_orders: int  # orders written to the journal by this step
    differences: list[str] = field(default_factory=list)  # problems a person should look at
    #: Where today's candles disagree with what was published. Nothing to act on.
    notes: list[str] = field(default_factory=list)
    watch: list[str] = field(default_factory=list)
    status: str = ""

    @property
    def unmeasured_fills(self) -> pd.DataFrame:
        """Fills with no 1-minute candles stored yet, so no measured slippage."""
        if self.fills.empty:
            return self.fills
        return self.fills[self.fills["first_minute_bps"].isna()]


# ---- which days and symbols to use ----------------------------------


def last_complete_day(
    frames: dict[str, pd.DataFrame], watch: list[str] | None = None, lookback: int = 20
) -> tuple[pd.Timestamp | None, list[date]]:
    """The newest day with a normal number of candles, and the newer days skipped."""
    names = [s for s in (watch or frames) if s in frames] or list(frames)
    counts: Counter = Counter()
    for symbol in names:
        counts.update(frames[symbol].index[-(lookback + 10):])
    days = sorted(counts)
    skipped: list[date] = []
    for i in range(len(days) - 1, -1, -1):
        earlier = [counts[d] for d in days[max(0, i - lookback):i]]
        if not earlier or counts[days[i]] >= COMPLETE_SHARE * median(earlier):
            return days[i], skipped[::-1]
        skipped.append(days[i].date())
    return None, skipped[::-1]


def most_traded(frames: dict[str, pd.DataFrame], day: pd.Timestamp, size: int) -> list[str]:
    """The ``size`` symbols with the highest median traded value up to ``day``."""
    recent = day - pd.Timedelta(days=10)
    scores = {}
    for symbol, frame in frames.items():
        if frame.empty or frame.index[-1] < recent:
            continue
        tail = frame.iloc[-TURNOVER_DAYS:]
        scores[symbol] = float((tail["close"] * tail["volume"]).median())
    return sorted(sorted(scores), key=lambda s: -scores[s])[:size]


# ---- the journal as the record of the past ---------------------------


class _Quiet:
    """A strategy's view of the account that notes its orders instead of placing them."""

    def __init__(self, ctx) -> None:
        self._ctx = ctx
        self.wanted: dict[tuple[str, str], int] = {}

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def _note(self, symbol: str, side: str, qty: int) -> None:
        if qty > 0:
            self.wanted[(symbol, side)] = self.wanted.get((symbol, side), 0) + int(qty)

    def buy(self, symbol: str, qty: int, product: Product = Product.DELIVERY, **kwargs) -> None:
        self._note(symbol, "BUY", qty)

    def sell(self, symbol: str, qty: int, product: Product = Product.DELIVERY, **kwargs) -> None:
        self._note(symbol, "SELL", qty)

    def close(self, symbol: str, product: Product = Product.DELIVERY, tag: str = "exit") -> None:
        qty = self._ctx.position(symbol, product)
        self._note(symbol, "SELL" if qty > 0 else "BUY", abs(qty))

    def cancel(self, order) -> None:
        pass

    def cancel_all(self, symbol: str | None = None) -> None:
        pass


class _Journaled(Strategy):
    """The account's strategy, with the journal in charge of the days it covers."""

    def __init__(self, inner: Strategy, journal: pd.DataFrame, through: date | None) -> None:
        self.inner = inner
        self.through = through
        self.published: dict[str, list] = {}
        for row in journal.itertuples():
            self.published.setdefault(row.signal_date, []).append(row)
        self.problems: list[str] = []
        self.notes: list[str] = []

    def prepare(self, data: MarketData) -> None:
        self.inner.prepare(data)

    def on_bar(self, ctx) -> None:
        today = ctx.now.date()
        if self.through is None or today > self.through:
            self.inner.on_bar(ctx)
            return

        quiet = _Quiet(ctx)
        self.inner.on_bar(quiet)
        wanted = dict(quiet.wanted)
        for row in self.published.get(today.isoformat(), []):
            label = f"{row.side} {row.symbol} (signal {row.signal_date})"
            close = ctx.last_close(row.symbol) if row.symbol in ctx.symbols else None
            if not close:
                self.problems.append(
                    f"{label} was published, but no candles are stored for {row.symbol} now, "
                    "so it is left out of the account. Check whether the stock was renamed or delisted."
                )
                wanted.pop((row.symbol, row.side), None)
                continue
            qty, scale = int(row.qty), float(row.reference_price) / close
            now_qty = wanted.pop((row.symbol, row.side), None)
            would = (
                "The candles stored now would not produce it." if now_qty is None
                else f"The candles stored now would give {now_qty}."
            )
            if abs(scale - 1.0) > ADJUSTMENT_BAND:
                qty = max(1, round(qty * scale))
                self.notes.append(
                    f"{label} was published for {int(row.qty)} shares at "
                    f"{float(row.reference_price):,.2f}. Its prices have since been adjusted for a "
                    f"split or bonus, so it counts as {qty} shares at {close:,.2f}."
                    + ("" if now_qty == qty else f" {would}")
                )
            elif now_qty is None:
                self.notes.append(f"{label} was published and stands. {would}")
            elif now_qty != qty:
                self.notes.append(f"{label} was published for {qty} shares and stands. {would}")
            if row.side == "BUY":
                ctx.buy(row.symbol, qty, Product.DELIVERY, tag="journal")
            else:
                ctx.sell(row.symbol, qty, Product.DELIVERY, tag="journal", reduce_only=True)
        for (symbol, side), qty in wanted.items():
            self.notes.append(
                f"The candles stored now would also give {side} {symbol} for {qty} shares on "
                f"{today.isoformat()}. It was not published then, so it is ignored. The usual "
                "cause is a split or bonus that makes an old price look affordable."
            )


def _read_journal(folder: Path) -> pd.DataFrame:
    path = folder / JOURNAL_FILE
    if path.exists():
        return pd.read_csv(path, dtype={"signal_date": str, "symbol": str, "side": str})
    return pd.DataFrame(columns=JOURNAL_COLUMNS)


def _journal_through(folder: Path) -> date | None:
    """The last day the journal covers: the newest day an earlier step used."""
    path = folder / STATE_FILE
    if path.exists():
        value = json.loads(path.read_text(encoding="utf-8")).get("journal_through")
        return date.fromisoformat(value) if value else None
    # An account from before this file existed: its equity curve ends on that day.
    equity = folder / "equity.csv"
    if (folder / JOURNAL_FILE).exists() and equity.exists():
        days = pd.read_csv(equity)["ts"]
        if len(days):
            return pd.Timestamp(days.iloc[-1]).date()
    return None


# ---- one step --------------------------------------------------------


def step(
    folder: Path,
    frames: dict[str, pd.DataFrame],
    *,
    now: pd.Timestamp | None = None,
    benchmark: pd.DataFrame | None = None,
    minute_reader: Callable[[str, date], pd.DataFrame] | None = None,
) -> StepResult:
    """Replay the account on ``frames`` (daily candles) and write its files."""
    folder = Path(folder)
    account = Account.load(folder)
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=MARKET_TZ)

    watch_path = folder / "watch.txt"
    watch = watch_path.read_text(encoding="utf-8").split() if watch_path.exists() else None
    day, skipped = last_complete_day(frames, watch)
    opening = pd.Timestamp(account.trade_from, tz=MARKET_TZ)
    if day is None or day < opening:
        result = StepResult(
            account, day.date() if day is not None else None, skipped, account.capital,
            account.capital, 0.0, None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 0,
        )
        result.status = _status(result)
        (folder / "status.md").write_text(result.status, encoding="utf-8")
        return result

    frames = {s: f[f.index <= day] for s, f in frames.items()}
    frames = {s: f for s, f in frames.items() if not f.empty}
    config = EngineConfig(
        capital=account.capital,
        slippage=SlippageModel(bps=account.slippage_bps),
        trade_from=account.trade_from,
        close_at_end=False,
    )
    through = _journal_through(folder)
    strategy = _Journaled(REGISTRY[account.strategy](**account.params), _read_journal(folder), through)
    run = run_backtest(MarketData(frames), strategy, config)

    orders = run.orders[run.orders["origin"] == "strategy"].copy()
    orders["signal_date"] = [ts.date().isoformat() for ts in orders["created_ts"]]
    orders["reference_price"] = [
        float(frames[s]["close"].asof(ts)) for s, ts in zip(orders["symbol"], orders["created_ts"])
    ]

    journal, new_orders = _update_journal(folder, orders, through, now)
    differences, notes = strategy.problems, strategy.notes
    through = max(through, day.date()) if through else day.date()
    (folder / STATE_FILE).write_text(
        json.dumps({"journal_through": through.isoformat()}, indent=1), encoding="utf-8"
    )
    fills = _fills(run, orders, journal, frames, account.slippage_bps, minute_reader)
    pending = orders[orders["status"] == "PENDING"]
    next_orders = pending[["signal_date", "symbol", "side", "qty", "reference_price"]].copy()
    next_orders["value"] = next_orders["qty"] * next_orders["reference_price"]

    positions = run.positions.copy()
    equity = float(run.equity.iloc[-1])
    cash = equity - float(positions["value"].sum())
    bench = None
    if benchmark is not None:
        closes = benchmark["close"][(benchmark.index >= opening) & (benchmark.index <= day)]
        if len(closes):
            bench = 100.0 * (float(closes.iloc[-1]) / float(closes.iloc[0]) - 1.0)

    # A held or ordered symbol with no candle on the newest day is priced at an old
    # close, and its order cannot fill. It may be suspended, or its data may have stopped.
    for symbol in sorted(set(positions["symbol"]) | set(pending["symbol"])):
        last = frames[symbol].index[-1]
        if last < day:
            differences.append(
                f"{symbol} is held or on order but has no candle after {last.date().isoformat()}. "
                "Check whether it is suspended or its data has stopped."
            )

    new_watch = sorted(set(most_traded(frames, day, WATCH_SIZE)) | set(positions["symbol"]))
    result = StepResult(
        account=account,
        data_through=day.date(),
        skipped_days=skipped,
        equity=equity,
        cash=cash,
        return_pct=100.0 * (equity / account.capital - 1.0),
        benchmark_return_pct=bench,
        positions=positions,
        next_orders=next_orders.reset_index(drop=True),
        fills=fills,
        new_orders=new_orders,
        differences=differences,
        notes=notes,
        watch=new_watch,
    )
    result.status = _status(result)

    watch_path.write_text("\n".join(new_watch) + "\n", encoding="utf-8")
    positions.to_csv(folder / "positions.csv", index=False)
    fills.to_csv(folder / "fills.csv", index=False)
    result.next_orders.to_csv(folder / "next-orders.csv", index=False)
    run.equity.to_csv(folder / "equity.csv")
    (folder / "status.md").write_text(result.status, encoding="utf-8")
    return result


def _update_journal(
    folder: Path, orders: pd.DataFrame, through: date | None, now: pd.Timestamp
) -> tuple[pd.DataFrame, int]:
    """Write down the orders of days the journal did not cover yet."""
    path = folder / JOURNAL_FILE
    journal = _read_journal(folder)
    known = set(zip(journal["signal_date"], journal["symbol"], journal["side"]))
    fresh = orders if through is None else orders[orders["signal_date"] > through.isoformat()]
    wanted = fresh.groupby(["signal_date", "symbol", "side"], sort=False).agg(
        qty=("qty", "sum"), reference_price=("reference_price", "first")
    ).reset_index()
    added = [
        row for _, row in wanted.iterrows()
        if (row["signal_date"], row["symbol"], row["side"]) not in known
    ]
    if added:
        rows = pd.DataFrame(added)[["signal_date", "symbol", "side", "qty", "reference_price"]]
        rows.insert(0, "published_at", now.isoformat(timespec="seconds"))
        journal = rows if journal.empty else pd.concat([journal, rows], ignore_index=True)
        tmp = path.with_suffix(".csv.tmp")
        journal.to_csv(tmp, index=False)
        tmp.replace(path)
    return journal, len(added)


def _fills(
    run,
    orders: pd.DataFrame,
    journal: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    assumed_bps: float,
    minute_reader: Callable[[str, date], pd.DataFrame] | None,
) -> pd.DataFrame:
    columns = [
        "date", "symbol", "side", "qty", "price", "open", "charges", "signal_date",
        "published_at", "on_time", "first_minute_bps", "five_minute_bps",
    ]
    if run.fills.empty:
        return pd.DataFrame(columns=columns)
    signal = dict(zip(orders["id"], orders["signal_date"]))
    published = {
        (row["signal_date"], row["symbol"], row["side"]): pd.Timestamp(row["published_at"])
        for _, row in journal.iterrows()
    }
    rows = []
    for fill in run.fills.itertuples():
        if fill.order_id not in signal:
            continue  # an exit the engine made on its own, such as a stop loss
        ts, buy = fill.ts, fill.side == "BUY"
        opened = float(frames[fill.symbol].at[ts, "open"])
        at = published.get((signal[fill.order_id], fill.symbol, fill.side))
        deadline = pd.Timestamp.combine(ts.date(), SESSION_OPEN).tz_localize(MARKET_TZ)
        first = five = float("nan")
        minutes = minute_reader(fill.symbol, ts.date()) if minute_reader else None
        if minutes is not None and not minutes.empty:
            first, five = _measured_bps(minutes, opened, buy)
        rows.append(
            {
                "date": ts.date().isoformat(),
                "symbol": fill.symbol,
                "side": fill.side,
                "qty": int(fill.qty),
                "price": float(fill.price),
                "open": opened,
                "charges": float(fill.charges),
                "signal_date": signal[fill.order_id],
                "published_at": at.isoformat(timespec="seconds") if at is not None else "",
                "on_time": bool(at is not None and at < deadline),
                "first_minute_bps": first,
                "five_minute_bps": five,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _measured_bps(minutes: pd.DataFrame, opened: float, buy: bool) -> tuple[float, float]:
    """How far the first minute and the first five minutes traded from the open.

    Positive means worse than the opening price for this order: higher for a
    buy, lower for a sale. Prices inside a candle are weighted by its volume.
    """
    start = pd.Timestamp.combine(minutes.index[0].date(), SESSION_OPEN).tz_localize(MARKET_TZ)
    sign = 1.0 if buy else -1.0
    # Minute candles are stored as they traded. After a split or bonus the daily
    # prices are adjusted and the minute ones are not, so bring them to one scale.
    session = minutes[minutes.index >= start]
    if not session.empty and opened > 0 and float(session["open"].iloc[0]) > 0:
        scale = opened / float(session["open"].iloc[0])
        if abs(scale - 1.0) > ADJUSTMENT_BAND:
            minutes = minutes.assign(**{c: minutes[c] * scale for c in ("open", "high", "low", "close")})
    out = []
    for length in (1, 5):
        part = minutes[(minutes.index >= start) & (minutes.index < start + pd.Timedelta(minutes=length))]
        volume = float(part["volume"].sum())
        if part.empty or volume <= 0 or opened <= 0:
            out.append(float("nan"))
            continue
        typical = (part["high"] + part["low"] + part["close"]) / 3.0
        price = float((typical * part["volume"]).sum() / volume)
        out.append(sign * (price / opened - 1.0) * 1e4)
    return out[0], out[1]


# ---- the status page -------------------------------------------------


def _rupees(value: float) -> str:
    return f"₹{value:,.0f}"


def _table(frame: pd.DataFrame, columns: dict[str, str]) -> list[str]:
    lines = ["| " + " | ".join(columns.values()) + " |", "|" + " --- |" * len(columns)]
    for _, row in frame.iterrows():
        cells = []
        for name in columns:
            value = row[name]
            if isinstance(value, float):
                value = f"{value:,.2f}"
            cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _status(r: StepResult) -> str:
    a = r.account
    lines = [
        f"# Paper account: {a.name}",
        "",
        "This is a paper account. No order is sent to any broker.",
        "",
        f"- Strategy: `{a.strategy}` with {a.params or 'default settings'}",
        f"- Opened on {a.trade_from.isoformat()} with {_rupees(a.capital)}",
    ]
    if r.data_through is None or r.data_through < a.trade_from:
        lines.append(
            "- No complete day of candles on or after the opening date yet, so nothing has happened."
        )
        if r.skipped_days:
            lines.append(_skipped(r.skipped_days))
        return "\n".join(lines) + "\n"

    lines.append(f"- Candles used through {r.data_through.isoformat()}")
    if r.skipped_days:
        lines.append(_skipped(r.skipped_days))
    lines.append(f"- Account value: {_rupees(r.equity)} ({r.return_pct:+.2f}% since opening)")
    if r.benchmark_return_pct is not None:
        lines.append(f"- {a.benchmark} over the same days: {r.benchmark_return_pct:+.2f}%")
    lines.append(f"- Cash: {_rupees(r.cash)}")

    lines += ["", "## Orders for the next session's open", ""]
    if r.next_orders.empty:
        lines.append("None.")
    else:
        lines += _table(
            r.next_orders,
            {"symbol": "Symbol", "side": "Side", "qty": "Shares",
             "reference_price": "Last close", "value": "Value"},
        )

    lines += ["", f"## Holdings ({len(r.positions)})", ""]
    if r.positions.empty:
        lines.append("None.")
    else:
        held = r.positions.copy()
        held["gain_pct"] = 100.0 * (held["last_price"] / held["avg_price"] - 1.0)
        lines += _table(
            held,
            {"symbol": "Symbol", "qty": "Shares", "avg_price": "Bought at",
             "last_price": "Last close", "value": "Value", "gain_pct": "Gain %"},
        )

    lines += ["", "## Fills", ""]
    if r.fills.empty:
        lines.append("None yet.")
    else:
        on_time = int(r.fills["on_time"].sum())
        lines.append(
            f"{len(r.fills)} fills. {on_time} had their order published before that session "
            f"opened, {len(r.fills) - on_time} did not."
        )
        measured = r.fills.dropna(subset=["first_minute_bps"])
        if measured.empty:
            lines.append("Slippage has not been measured yet: no 1-minute candles are stored for the fill days.")
        else:
            lines.append(
                f"Measured on {len(measured)} fills against the opening price: the first minute "
                f"traded {measured['first_minute_bps'].mean():+.1f} basis points worse on average, "
                f"the first five minutes {measured['five_minute_bps'].mean():+.1f}. "
                f"The account assumes {a.slippage_bps:g}."
            )

    lines += ["", "## Checks", ""]
    lines += [f"- {d}" for d in r.differences] or [
        "- Every published order is in the account as published, and every holding has a current candle."
    ]
    if r.notes:
        lines += ["", "## Notes", "", "Where today's candles disagree with what was published. "
                  "The published orders stand, so there is nothing to do.", ""]
        lines += [f"- {n}" for n in r.notes]
    return "\n".join(lines) + "\n"


def _skipped(days: list[date]) -> str:
    shown = ", ".join(d.isoformat() for d in days)
    return f"- Left out because their candles are incomplete so far: {shown}"

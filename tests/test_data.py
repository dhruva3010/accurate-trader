from datetime import date

import pandas as pd

from accurate_trader.brokers.base import Broker, BrokerError
from accurate_trader.data import CandleStore, download_candles
from accurate_trader.data.download import missing_ranges
from accurate_trader.models import Instrument, Interval, empty_candles

DAY = Interval.parse("1d")


def daily(start, closes):
    index = pd.date_range(start, periods=len(closes), freq="D", tz="Asia/Kolkata", name="ts")
    return pd.DataFrame(
        {"open": closes, "high": closes, "low": closes, "close": closes, "volume": 1.0, "oi": 0.0},
        index=index,
    )


def test_write_then_read_round_trips(tmp_path):
    store = CandleStore(tmp_path)
    assert store.read("TCS", DAY).empty
    assert store.coverage("TCS", DAY) is None
    assert store.write("TCS", DAY, daily("2025-01-01", [1, 2, 3])) == 3
    frame = store.read("TCS", DAY)
    assert frame["close"].tolist() == [1.0, 2.0, 3.0]
    assert str(frame.index.tz) == "Asia/Kolkata"
    assert store.coverage("TCS", DAY) == (date(2025, 1, 1), date(2025, 1, 3))
    assert store.symbols(DAY) == ["TCS"]


def test_new_rows_merge_and_replace_overlaps(tmp_path):
    store = CandleStore(tmp_path)
    store.write("TCS", DAY, daily("2025-01-01", [1, 2, 3]))
    total = store.write("TCS", DAY, daily("2025-01-03", [30, 4]))
    assert total == 4
    assert store.read("TCS", DAY)["close"].tolist() == [1.0, 2.0, 30.0, 4.0]


def test_read_limits_to_whole_days(tmp_path):
    store = CandleStore(tmp_path)
    minutes = pd.date_range("2025-01-01 09:15", periods=3, freq="1D", tz="Asia/Kolkata", name="ts")
    frame = daily("2025-01-01", [1, 2, 3])
    frame.index = minutes
    store.write("TCS", Interval.parse("1m"), frame)
    got = store.read("TCS", Interval.parse("1m"), date(2025, 1, 2), date(2025, 1, 2))
    assert got["close"].tolist() == [2.0]


def test_symbols_with_awkward_characters_are_storable(tmp_path):
    store = CandleStore(tmp_path)
    store.write("M&M", DAY, daily("2025-01-01", [1]))
    assert store.read("M&M", DAY)["close"].tolist() == [1.0]


def test_missing_ranges():
    jan, feb, mar = date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1)
    assert missing_ranges(None, jan, mar) == [(jan, mar)]
    # Stored Feb only: fetch before it, and from its last day onward.
    assert missing_ranges((feb, date(2025, 2, 28)), jan, mar) == [
        (jan, date(2025, 1, 31)),
        (date(2025, 2, 28), mar),
    ]
    # Fully covered already, and the request ends before the stored end.
    assert missing_ranges((jan, mar), feb, date(2025, 2, 10)) == []
    assert missing_ranges(None, mar, jan) == []


class FakeBroker(Broker):
    name = "fake"

    def __init__(self):
        self.requests = []

    def instruments(self):
        return [Instrument("TCS", "K|TCS", "NSE_EQ"), Instrument("BAD", "K|BAD", "NSE_EQ")]

    def historical_candles(self, instrument, interval, start, end):
        self.requests.append((instrument.symbol, start, end))
        if instrument.symbol == "BAD":
            raise BrokerError("boom")
        days = pd.date_range(start, end, freq="D")
        return daily(start.isoformat(), list(range(len(days)))) if len(days) else empty_candles()


def test_download_is_incremental_and_survives_one_bad_symbol(tmp_path):
    store, broker = CandleStore(tmp_path, "fake"), FakeBroker()
    first = download_candles(broker, store, ["TCS", "BAD", "NOSUCH"], DAY, date(2025, 1, 1), date(2025, 1, 5))
    assert first.saved == {"TCS": 5}
    assert set(first.failed) == {"BAD", "NOSUCH"}

    broker.requests.clear()
    second = download_candles(broker, store, ["TCS"], DAY, date(2025, 1, 1), date(2025, 1, 8))
    # Only the tail is fetched, starting from the last stored day.
    assert broker.requests == [("TCS", date(2025, 1, 5), date(2025, 1, 8))]
    assert second.saved == {"TCS": 8}

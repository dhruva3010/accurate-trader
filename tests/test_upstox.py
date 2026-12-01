import gzip
import json
from datetime import date

import pytest

from accurate_trader.brokers.base import BrokerError
from accurate_trader.brokers.upstox import (
    RateLimiter,
    UpstoxBroker,
    parse_candles,
    request_windows,
)
from accurate_trader.models import Instrument, Interval

RELIANCE = Instrument("RELIANCE", "NSE_EQ|INE002A01018", "NSE_EQ", "RELIANCE INDUSTRIES LTD")


class FakeResponse:
    def __init__(self, status=200, body=None, content=b""):
        self.status_code = status
        self._body = body if body is not None else {}
        self.content = content
        self.text = json.dumps(self._body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers or {}))
        return self.responses.pop(0)


def candle_body(*rows):
    return {"status": "success", "data": {"candles": [list(r) for r in rows]}}


def broker(session, token="tok"):
    return UpstoxBroker(
        token, session=session, rate_limiter=RateLimiter(limits=((1.0, 1000),)), sleep=lambda s: None
    )


# ---- request windows -------------------------------------------------


def test_short_minute_candles_are_requested_one_calendar_month_at_a_time():
    windows = request_windows(Interval.parse("1m"), date(2025, 1, 20), date(2025, 3, 5))
    assert windows == [
        (date(2025, 1, 20), date(2025, 1, 31)),
        (date(2025, 2, 1), date(2025, 2, 28)),
        (date(2025, 3, 1), date(2025, 3, 5)),
    ]


def test_long_minute_and_hourly_candles_are_requested_by_quarter():
    assert request_windows(Interval.parse("30m"), date(2025, 2, 10), date(2025, 7, 1)) == [
        (date(2025, 2, 10), date(2025, 3, 31)),
        (date(2025, 4, 1), date(2025, 6, 30)),
        (date(2025, 7, 1), date(2025, 7, 1)),
    ]
    assert len(request_windows(Interval.parse("1h"), date(2025, 1, 1), date(2025, 12, 31))) == 4


def test_daily_candles_are_requested_in_pieces_under_a_decade():
    windows = request_windows(Interval.parse("1d"), date(2003, 6, 1), date(2026, 12, 1))
    assert windows[0] == (date(2003, 6, 1), date(2004, 12, 31))
    assert windows[-1] == (date(2025, 1, 1), date(2026, 12, 1))
    assert all((hi - lo).days < 3653 for lo, hi in windows)
    # Pieces are contiguous and do not overlap.
    for (_, hi), (lo, _) in zip(windows, windows[1:]):
        assert (lo - hi).days == 1


def test_weekly_candles_need_one_request_and_empty_ranges_need_none():
    assert request_windows(Interval.parse("1w"), date(2000, 1, 1), date(2026, 1, 1)) == [
        (date(2000, 1, 1), date(2026, 1, 1))
    ]
    assert request_windows(Interval.parse("1d"), date(2025, 2, 1), date(2025, 1, 1)) == []


# ---- parsing ---------------------------------------------------------


def test_candles_are_parsed_sorted_and_in_market_time():
    frame = parse_candles(
        candle_body(
            ["2025-01-02T09:16:00+05:30", 101, 103, 100, 102, 500, 0],
            ["2025-01-02T09:15:00+05:30", 100, 102, 99, 101, 900, 0],
        )
    )
    assert list(frame.columns) == ["open", "high", "low", "close", "volume", "oi"]
    assert str(frame.index.tz) == "Asia/Kolkata"
    assert frame.index[0].isoformat() == "2025-01-02T09:15:00+05:30"
    assert frame["close"].tolist() == [101.0, 102.0]


def test_empty_and_malformed_responses():
    assert parse_candles(candle_body()).empty
    with pytest.raises(BrokerError):
        parse_candles({"status": "error"})


# ---- requests --------------------------------------------------------


def test_candle_request_url_and_token_header():
    session = FakeSession([FakeResponse(body=candle_body(["2025-01-02T00:00:00+05:30", 1, 2, 1, 2, 10, 0]))])
    frame = broker(session).historical_candles(
        RELIANCE, Interval.parse("1d"), date(2025, 1, 1), date(2025, 1, 10)
    )
    url, headers = session.calls[0]
    # The key is URL-encoded and the end date comes before the start date.
    assert url == (
        "https://api.upstox.com/v3/historical-candle/NSE_EQ%7CINE002A01018/days/1/2025-01-10/2025-01-01"
    )
    assert headers["Authorization"] == "Bearer tok"
    assert len(frame) == 1


def test_no_authorization_header_without_a_token():
    session = FakeSession([FakeResponse(body=candle_body())])
    broker(session, token=None).historical_candles(
        RELIANCE, Interval.parse("1d"), date(2025, 1, 1), date(2025, 1, 2)
    )
    assert "Authorization" not in session.calls[0][1]


def test_multiple_windows_are_joined_without_duplicates():
    jan = candle_body(["2025-01-31T15:29:00+05:30", 1, 1, 1, 1, 1, 0])
    feb = candle_body(
        ["2025-01-31T15:29:00+05:30", 1, 1, 1, 1, 1, 0],
        ["2025-02-03T09:15:00+05:30", 2, 2, 2, 2, 1, 0],
    )
    session = FakeSession([FakeResponse(body=jan), FakeResponse(body=feb)])
    frame = broker(session).historical_candles(
        RELIANCE, Interval.parse("1m"), date(2025, 1, 30), date(2025, 2, 3)
    )
    assert len(session.calls) == 2
    assert len(frame) == 2


def test_daily_candles_are_stamped_at_midnight_with_one_row_per_day():
    # Shapes copied from the live API: ABB around 2015-12-31 and TECHM in 2006.
    body = candle_body(
        ["2016-01-04T09:15:00+05:30", 872.6, 880.3, 867.9, 875.85, 73089, 0],
        ["2016-01-01T09:16:00+05:30", 874.75, 879.65, 868.7, 872.95, 21132, 0],
        ["2015-12-31T09:15:00+05:30", 872.8, 879.25, 868.7, 871.45, 27557, 0],
        ["2015-12-31T00:00:00+05:30", 872.8, 879.25, 868.7, 871.45, 27557, 0],
        ["2015-12-30T00:00:00+05:30", 875.9, 877.7, 867.9, 870.55, 21509, 0],
        ["2015-12-29T12:00:00+05:30", 879.65, 880.4, 869.35, 873.05, 58867, 0],
    )
    session = FakeSession([FakeResponse(body=body)])
    frame = broker(session).historical_candles(
        RELIANCE, Interval.parse("1d"), date(2015, 12, 29), date(2016, 1, 4)
    )
    assert [ts.isoformat() for ts in frame.index] == [
        "2015-12-29T00:00:00+05:30",
        "2015-12-30T00:00:00+05:30",
        "2015-12-31T00:00:00+05:30",
        "2016-01-01T00:00:00+05:30",
        "2016-01-04T00:00:00+05:30",
    ]
    assert frame["close"].tolist() == [873.05, 870.55, 871.45, 872.95, 875.85]


def test_intraday_candles_keep_their_time_of_day():
    body = candle_body(["2025-01-02T09:15:00+05:30", 100, 102, 99, 101, 900, 0])
    session = FakeSession([FakeResponse(body=body)])
    frame = broker(session).historical_candles(
        RELIANCE, Interval.parse("1m"), date(2025, 1, 2), date(2025, 1, 2)
    )
    assert frame.index[0].isoformat() == "2025-01-02T09:15:00+05:30"


def test_requests_before_available_history_are_clipped():
    session = FakeSession([FakeResponse(body=candle_body())])
    broker(session).historical_candles(
        RELIANCE, Interval.parse("1h"), date(2021, 6, 1), date(2022, 1, 31)
    )
    assert session.calls[0][0].endswith("/hours/1/2022-01-31/2022-01-01")


def test_rate_limited_requests_are_retried():
    session = FakeSession(
        [FakeResponse(status=429), FakeResponse(status=503), FakeResponse(body=candle_body())]
    )
    broker(session).historical_candles(RELIANCE, Interval.parse("1d"), date(2025, 1, 1), date(2025, 1, 2))
    assert len(session.calls) == 3


def test_retries_give_up_eventually():
    session = FakeSession([FakeResponse(status=500)] * 5)
    with pytest.raises(BrokerError, match="after 5 attempts"):
        broker(session).historical_candles(
            RELIANCE, Interval.parse("1d"), date(2025, 1, 1), date(2025, 1, 2)
        )


def test_client_errors_are_not_retried_and_carry_the_message():
    body = {"status": "error", "errors": [{"errorCode": "UDAPI1021", "message": "Invalid date range"}]}
    session = FakeSession([FakeResponse(status=400, body=body)])
    with pytest.raises(BrokerError, match="Invalid date range"):
        broker(session).historical_candles(
            RELIANCE, Interval.parse("1d"), date(2025, 1, 1), date(2025, 1, 2)
        )
    assert len(session.calls) == 1


def test_expired_token_gives_a_clear_message():
    session = FakeSession([FakeResponse(status=401)])
    with pytest.raises(BrokerError, match="expire daily"):
        broker(session).historical_candles(
            RELIANCE, Interval.parse("1d"), date(2025, 1, 1), date(2025, 1, 2)
        )


# ---- rate limiter ----------------------------------------------------


def test_rate_limiter_waits_when_a_window_is_full():
    now = [0.0]
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(limits=((1.0, 2), (10.0, 3)), clock=lambda: now[0], sleep=sleep)
    limiter.acquire()
    limiter.acquire()
    assert waits == []
    limiter.acquire()  # third in the same second must wait for the 1-second window
    assert waits == [pytest.approx(1.0)]
    limiter.acquire()  # fourth must wait for the 10-second window
    assert now[0] == pytest.approx(10.0)


# ---- instruments -----------------------------------------------------


def test_instrument_file_is_filtered_to_equities_and_indices(tmp_path):
    rows = [
        {"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": "RELIANCE",
         "name": "RELIANCE INDUSTRIES LTD", "instrument_key": "NSE_EQ|INE002A01018",
         "isin": "INE002A01018", "tick_size": 5.0, "lot_size": 1},
        {"segment": "NSE_EQ", "instrument_type": "BE", "trading_symbol": "JOCIL",
         "name": "JOCIL LIMITED", "instrument_key": "NSE_EQ|INE839G01010"},
        {"segment": "NSE_INDEX", "instrument_type": "INDEX", "trading_symbol": "NIFTY",
         "name": "Nifty 50", "instrument_key": "NSE_INDEX|Nifty 50"},
        {"segment": "NSE_FO", "instrument_type": "FUT", "trading_symbol": "RELIANCE FUT",
         "name": "RELIANCE", "instrument_key": "NSE_FO|12345"},
    ]
    session = FakeSession([FakeResponse(content=gzip.compress(json.dumps(rows).encode()))])
    b = UpstoxBroker(None, session=session, cache_dir=tmp_path)

    assert [i.symbol for i in b.instruments()] == ["RELIANCE", "NIFTY"]
    assert b.instrument("reliance").key == "NSE_EQ|INE002A01018"
    assert b.instrument("reliance").tick_size == pytest.approx(0.05)
    assert b.instrument("Nifty 50").is_index
    with pytest.raises(BrokerError):
        b.instrument("NOSUCH")

    # A second adapter reads the cached file and makes no request.
    again = UpstoxBroker(None, session=FakeSession([]), cache_dir=tmp_path)
    assert len(again.instruments()) == 2

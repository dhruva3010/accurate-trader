"""Upstox adapter: instrument list and historical candles (API v3).

Limits below are from the Historical Candle Data V3 documentation, read on
2 December 2026:
https://upstox.com/developer/api-documentation/v3/get-historical-candle-data
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from bisect import bisect_right
from datetime import date, datetime, timedelta
from datetime import time as time_of_day
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import pandas as pd
import requests

from ..models import CANDLE_COLUMNS, MARKET_TZ, Instrument, Interval, empty_candles, normalise_candles
from .base import Broker, BrokerError

log = logging.getLogger(__name__)

API_BASE = "https://api.upstox.com/v3"
INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"

#: Earliest history Upstox serves for each kind of candle.
INTRADAY_HISTORY_START = date(2022, 1, 1)
DAILY_HISTORY_START = date(2000, 1, 1)

#: Share series kept from the instrument file. EQ is the normal series. BE and
#: BZ are trade-for-trade series: delivery only, which a stock can be moved into
#: at any time. Seen on 2 December 2026: BALKRISHNA was EQ one day and BE the
#: next. Dropping those rows would stop the candles of a stock that is held.
EQUITY_SERIES = ("EQ", "BE", "BZ")

#: Upstox keeps the current session's candles on a separate path and moves them
#: into history some hours after midnight. Today's daily and minute candles are
#: only asked for after this time, when the session and its closing auction are
#: over. Checked on 2 December 2026 at 16:05 IST: the path answered without a
#: token, its daily candle already carried the closing auction price, and it
#: held all 375 one-minute candles of the day.
TODAY_READY_AT = time_of_day(16, 0)

#: Upstox allows 50 requests a second, 500 a minute and 2,000 per 30 minutes.
#: These defaults stay under each limit.
DEFAULT_RATE_LIMITS = ((1.0, 20), (60.0, 450), (1800.0, 1900))


class RateLimiter:
    """Blocks until a request fits inside every (window seconds, max requests) limit."""

    def __init__(
        self,
        limits: tuple[tuple[float, int], ...] = DEFAULT_RATE_LIMITS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._limits = limits
        self._clock = clock
        self._sleep = sleep
        self._stamps: list[float] = []

    def acquire(self) -> None:
        longest = max(window for window, _ in self._limits)
        while True:
            now = self._clock()
            cutoff = bisect_right(self._stamps, now - longest)
            if cutoff:
                del self._stamps[:cutoff]
            wait = 0.0
            for window, cap in self._limits:
                first_inside = bisect_right(self._stamps, now - window)
                if len(self._stamps) - first_inside >= cap:
                    # The request that must leave the window before we may send.
                    oldest_blocking = self._stamps[len(self._stamps) - cap]
                    wait = max(wait, oldest_blocking + window - now)
            if wait <= 0:
                self._stamps.append(now)
                return
            self._sleep(wait)


def _month_end(d: date) -> date:
    first_next = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return first_next - timedelta(days=1)


def _quarter_end(d: date) -> date:
    last_month = ((d.month - 1) // 3 + 1) * 3
    return _month_end(date(d.year, last_month, 1))


def _five_year_end(d: date) -> date:
    return date(d.year - d.year % 5 + 4, 12, 31)


def request_windows(interval: Interval, start: date, end: date) -> list[tuple[date, date]]:
    """Split a date range into pieces that respect Upstox's per-request limits.

    Candles of 1 to 15 minutes allow one month per request. Longer minute
    candles and hourly candles allow one quarter. Daily candles allow a
    decade, and five-year pieces are used. Weekly and monthly have no limit.
    """
    if start > end:
        return []
    if interval.unit == "minutes" and interval.n <= 15:
        boundary = _month_end
    elif interval.unit in ("minutes", "hours"):
        boundary = _quarter_end
    elif interval.unit == "days":
        boundary = _five_year_end
    else:
        return [(start, end)]
    windows = []
    cursor = start
    while cursor <= end:
        stop = min(boundary(cursor), end)
        windows.append((cursor, stop))
        cursor = stop + timedelta(days=1)
    return windows


def parse_candles(payload: dict) -> pd.DataFrame:
    """Turn an Upstox candle response into the standard candle frame."""
    try:
        rows = payload["data"]["candles"]
    except (KeyError, TypeError) as exc:
        raise BrokerError(f"Unexpected candle response from Upstox: {str(payload)[:200]}") from exc
    if not rows:
        return empty_candles()
    frame = pd.DataFrame(rows).iloc[:, :7]
    frame.columns = ["ts", *CANDLE_COLUMNS][: frame.shape[1]]
    if "oi" not in frame:
        frame["oi"] = 0.0
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True).dt.tz_convert(MARKET_TZ)
    return normalise_candles(frame.set_index("ts"))


def _at_midnight(candles: pd.DataFrame) -> pd.DataFrame:
    """Stamp each daily or longer candle at midnight of its trading day.

    Upstox stamps most daily candles at 00:00, but not all. Seen on the live
    API on 2 December 2026: ABB and about 160 other Nifty 200 stocks carry
    09:15 (sometimes 09:16 or later) from 2015-12-31 to 2018-11-30, TECHM
    carries 12:00 from 2006, and 2015-12-31 arrives twice, once with each
    stamp and the same prices. Left alone, one trading day would occupy
    several points on a backtest's shared timeline.
    """
    out = candles.copy()
    out.index = out.index.normalize()
    return normalise_candles(out)


class UpstoxBroker(Broker):
    name = "upstox"

    def __init__(
        self,
        access_token: str | None = None,
        *,
        cache_dir: Path | None = None,
        session: requests.Session | None = None,
        rate_limiter: RateLimiter | None = None,
        max_retries: int = 4,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._token = access_token
        self._cache_dir = cache_dir
        self._session = session or requests.Session()
        self._limiter = rate_limiter or RateLimiter()
        self._max_retries = max_retries
        self._sleep = sleep
        self._now = now or (lambda: pd.Timestamp.now(tz=MARKET_TZ))
        self._instruments: list[Instrument] | None = None

    # ---- instruments -------------------------------------------------

    def instruments(self) -> list[Instrument]:
        if self._instruments is None:
            self._instruments = self._parse_instruments(self._load_instrument_file())
        return self._instruments

    def _load_instrument_file(self) -> list[dict]:
        cache = self._cache_dir / "upstox_NSE.json.gz" if self._cache_dir else None
        if cache and cache.exists() and time.time() - cache.stat().st_mtime < 12 * 3600:
            return json.loads(gzip.decompress(cache.read_bytes()))
        response = self._session.get(INSTRUMENTS_URL, timeout=60)
        if response.status_code != 200:
            raise BrokerError(
                f"Could not download the Upstox instrument list (HTTP {response.status_code})."
            )
        raw = response.content
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(raw)
        return json.loads(gzip.decompress(raw))

    @staticmethod
    def _parse_instruments(rows: list[dict]) -> list[Instrument]:
        out = []
        for row in rows:
            segment = row.get("segment")
            kind = row.get("instrument_type")
            is_equity = segment == "NSE_EQ" and kind in EQUITY_SERIES
            is_index = segment == "NSE_INDEX"
            if not (is_equity or is_index) or not row.get("instrument_key"):
                continue
            out.append(
                Instrument(
                    symbol=str(row.get("trading_symbol") or row.get("name") or ""),
                    key=row["instrument_key"],
                    segment=segment,
                    name=str(row.get("name") or ""),
                    isin=str(row.get("isin") or ""),
                    tick_size=float(row.get("tick_size") or 5.0) / 100.0,  # file gives paise
                    lot_size=int(row.get("lot_size") or 1),
                )
            )
        return out

    # ---- candles -----------------------------------------------------

    def historical_candles(
        self, instrument: Instrument, interval: Interval, start: date, end: date
    ) -> pd.DataFrame:
        earliest = INTRADAY_HISTORY_START if interval.is_intraday else DAILY_HISTORY_START
        if start < earliest:
            log.warning(
                "Upstox has no %s candles before %s; starting there instead of %s.",
                interval, earliest, start,
            )
            start = earliest
        frames = [
            parse_candles(self._get(self._candle_url(instrument, interval, lo, hi)))
            for lo, hi in request_windows(interval, start, end)
        ]
        if interval.unit in ("days", "minutes"):
            # First in the list, so that history wins once it holds the same day.
            frames.insert(0, self._todays_candles(instrument, interval, start, end))
        frames = [f for f in frames if not f.empty]
        if not frames:
            return empty_candles()
        candles = normalise_candles(pd.concat(frames))
        return candles if interval.is_intraday else _at_midnight(candles)

    def _todays_candles(
        self, instrument: Instrument, interval: Interval, start: date, end: date
    ) -> pd.DataFrame:
        """Today's candles from the current-session path, once the session is over."""
        now = pd.Timestamp(self._now()).tz_convert(MARKET_TZ)
        today = now.date()
        if not start <= today <= end or now.time() < TODAY_READY_AT or now.weekday() >= 5:
            return empty_candles()
        key = quote(instrument.key, safe="")
        candles = parse_candles(
            self._get(f"{API_BASE}/historical-candle/intraday/{key}/{interval.unit}/{interval.n}")
        )
        if not interval.is_intraday:
            candles = _at_midnight(candles)
        # On a holiday the path may still hold the previous session. Keep only today.
        return candles[candles.index.date == today]

    @staticmethod
    def _candle_url(instrument: Instrument, interval: Interval, start: date, end: date) -> str:
        key = quote(instrument.key, safe="")
        # Upstox puts the end date before the start date in the path.
        return (
            f"{API_BASE}/historical-candle/{key}/{interval.unit}/{interval.n}"
            f"/{end.isoformat()}/{start.isoformat()}"
        )

    def _get(self, url: str) -> dict:
        headers = {"Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        last_problem = ""
        for attempt in range(self._max_retries + 1):
            self._limiter.acquire()
            try:
                response = self._session.get(url, headers=headers, timeout=30)
            except requests.RequestException as exc:
                last_problem = f"network error: {exc}"
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code == 401:
                    raise BrokerError(
                        "Upstox rejected the access token. Standard tokens expire daily; "
                        "generate a new one and set UPSTOX_ACCESS_TOKEN."
                    )
                last_problem = f"HTTP {response.status_code}: {_error_message(response)}"
                if response.status_code != 429 and response.status_code < 500:
                    raise BrokerError(f"Upstox request failed ({last_problem}).")
            if attempt < self._max_retries:
                self._sleep(2.0**attempt)
        raise BrokerError(
            f"Upstox request failed after {self._max_retries + 1} attempts ({last_problem})."
        )


def _error_message(response: requests.Response) -> str:
    try:
        body = response.json()
        errors = body.get("errors") or []
        if errors and isinstance(errors[0], dict):
            return str(errors[0].get("message") or errors[0])
        return str(body)[:200]
    except ValueError:
        return response.text[:200]

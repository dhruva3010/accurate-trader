"""Where the news comes from, and how a feed is turned into items.

Only published feeds are read: the exchanges' announcement feeds and the RSS
feeds of established outlets. Each run makes one request per feed. Article
pages are never opened, so the model sees the headline and the summary the
publisher chose to syndicate, with a link back to the original.

Social media, forums and tip channels are deliberately not sources.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from ..models import MARKET_TZ
from .items import NewsItem, clean_text, item_id, shorten

#: A feed larger than this is not parsed.
MAX_FEED_BYTES = 8_000_000
TIMEOUT_SECONDS = 30

#: Sent with every request. Several of these sites refuse requests that do not
#: look like a browser or a feed reader.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*",
    "Accept-Language": "en-IN,en;q=0.9",
}


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    kind: str  # "filing" or "news"


#: Checked on 10 December 2026. Left out on purpose:
#: * BSE's announcement feed. It repeats the NSE filings of companies listed on
#:   both exchanges with no more detail, inside about 10,000 mutual fund notices a day.
#: * Moneycontrol. Its RSS feeds still answer but have not been updated since 2024.
#: * Reuters, which publishes no public feed.
DEFAULT_SOURCES: tuple[Source, ...] = (
    Source("NSE announcements", "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml", "filing"),
    Source("Economic Times markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", "news"),
    Source("Economic Times stocks", "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms", "news"),
    Source("Business Standard markets", "https://www.business-standard.com/rss/markets-106.rss", "news"),
    Source("Business Standard companies", "https://www.business-standard.com/rss/companies-101.rss", "news"),
    Source("Mint markets", "https://www.livemint.com/rss/markets", "news"),
    Source("Mint companies", "https://www.livemint.com/rss/companies", "news"),
)


def load_sources(path: Path) -> tuple[Source, ...]:
    """Sources from ``sources.json`` in the agent's folder, or the defaults.

    The file is a list of ``{"name": ..., "url": ..., "kind": "filing" or "news"}``.
    """
    if not path.exists():
        return DEFAULT_SOURCES
    rows = json.loads(path.read_text(encoding="utf-8"))
    sources = []
    for row in rows:
        if row.get("kind") not in ("filing", "news"):
            raise ValueError(f"{path}: kind must be 'filing' or 'news' in {row!r}")
        if not str(row.get("url", "")).startswith("https://"):
            raise ValueError(f"{path}: url must start with https:// in {row!r}")
        sources.append(Source(str(row["name"]), str(row["url"]), row["kind"]))
    return tuple(sources)


#: Date layouts seen in Indian feeds that are not standard RSS dates. They
#: carry no time zone and are in Indian time.
_LOCAL_FORMATS = (
    "%d-%b-%Y %H:%M:%S",
    "%d-%b-%Y %H:%M",
    "%d %b %Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%B %d, %Y %I:%M %p",
    "%d-%b-%Y",
)


def parse_time(raw: str | None) -> pd.Timestamp | None:
    """A feed's date as a time in MARKET_TZ, or None when it cannot be read."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        stamp = pd.Timestamp(parsedate_to_datetime(text))
    except (TypeError, ValueError):
        stamp = None
    if stamp is None:
        for layout in _LOCAL_FORMATS:
            try:
                stamp = pd.Timestamp(pd.to_datetime(text, format=layout))
                break
            except (TypeError, ValueError):
                continue
    if stamp is None:
        try:
            stamp = pd.Timestamp(text)  # ISO 8601, as Atom feeds use
        except (TypeError, ValueError):
            return None
    if stamp is pd.NaT:
        return None
    return stamp.tz_localize(MARKET_TZ) if stamp.tzinfo is None else stamp.tz_convert(MARKET_TZ)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _fields(node: ET.Element) -> dict[str, ET.Element]:
    """Child elements by name without namespace. The first of each name wins."""
    out: dict[str, ET.Element] = {}
    for child in node:
        out.setdefault(_local(child.tag), child)
    return out


def parse_feed(content: bytes | str, source: Source) -> list[NewsItem]:
    """Items of an RSS 2.0 or Atom feed. Entries without a title are skipped."""
    root = ET.fromstring(content)
    entries = [n for n in root.iter() if _local(n.tag) in ("item", "entry")]
    items: list[NewsItem] = []
    for entry in entries:
        f = _fields(entry)

        def text(*names: str) -> str:
            for name in names:
                if name in f and (f[name].text or "").strip():
                    return f[name].text or ""
            return ""

        title = clean_text(text("title"))
        if not title:
            continue
        link = text("link", "guid", "id").strip()
        if not link and "link" in f:  # Atom keeps the address in an attribute
            link = f["link"].get("href", "").strip()
        if not link.startswith("http"):
            link = ""
        summary = clean_text(text("description", "summary", "encoded", "content"))
        if summary == title:
            summary = ""
        when = text("pubdate", "published", "updated", "date")
        items.append(
            NewsItem(
                id=item_id(link, source.name, title, summary, when.strip()),
                source=source.name,
                kind=source.kind,
                published=parse_time(when),
                title=title,
                summary=shorten(summary),
                url=link,
            )
        )
    return items


def fetch(source: Source, session: requests.Session) -> list[NewsItem]:
    response = session.get(source.url, headers=HEADERS, timeout=TIMEOUT_SECONDS)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}")
    if len(response.content) > MAX_FEED_BYTES:
        raise RuntimeError(f"feed is {len(response.content):,} bytes, over the limit")
    return parse_feed(response.content, source)


def fetch_all(
    sources: tuple[Source, ...] | list[Source],
    session: requests.Session | None = None,
    fetch_one: Callable[[Source, requests.Session], list[NewsItem]] = fetch,
) -> tuple[list[NewsItem], dict[str, str]]:
    """Items from every source, and why each failed source failed.

    One source failing never stops the others. An item that appears in two
    feeds is kept once, from the first feed that had it.
    """
    session = session or requests.Session()
    items: dict[str, NewsItem] = {}
    failures: dict[str, str] = {}
    for source in sources:
        try:
            found = fetch_one(source, session)
        except (requests.RequestException, RuntimeError, ET.ParseError) as exc:
            failures[source.name] = str(exc) or type(exc).__name__
            continue
        if not found:
            failures[source.name] = "the feed had no items"
        for item in found:
            items.setdefault(item.id, item)
    return list(items.values()), failures

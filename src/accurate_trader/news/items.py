"""One piece of news: an exchange filing or an article summary from a feed."""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass

import pandas as pd

#: Feed summaries longer than this are cut at a word boundary. A summary is a
#: teaser for the article, and the model is told when it has been cut.
MAX_SUMMARY_CHARS = 1200

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def clean_text(raw: str | None) -> str:
    """Plain text from a feed field: tags removed, entities decoded, spaces collapsed."""
    if not raw:
        return ""
    text = html.unescape(_TAG.sub(" ", html.unescape(raw)))
    return _SPACE.sub(" ", text).strip()


def shorten(text: str, limit: int = MAX_SUMMARY_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " [cut]"


def item_id(url: str, source: str, title: str, summary: str = "", published: str = "") -> str:
    """Stable id of an item.

    An article that appears in two feeds of one site has the same address and
    title, so it gets one id. Exchange filings often have no address, or share
    one document between many filings, so the address alone is not enough.
    """
    address = url.split("#")[0].strip()
    key = f"{address}|{title}" if address else f"{source}|{title}|{summary}|{published}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class NewsItem:
    id: str
    source: str  # the feed's name, e.g. "NSE announcements"
    kind: str  # "filing" for exchange filings, "news" for articles
    published: pd.Timestamp | None  # in MARKET_TZ; None when the feed gives no time
    title: str
    summary: str
    url: str

    @property
    def text(self) -> str:
        """Everything the model is shown of this item, and what a quote is checked against."""
        return f"{self.title}\n{self.summary}".strip()

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "kind": self.kind,
            "published": self.published.isoformat() if self.published is not None else None,
            "title": self.title,
            "summary": self.summary,
            "url": self.url,
        }

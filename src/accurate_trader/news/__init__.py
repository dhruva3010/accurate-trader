"""News agent: reads exchange filings and news feeds, asks a language model which
stocks an item is likely to move, and keeps a scorecard of every call.

It produces a watchlist and a report. It never places an order.
"""

from .agent import NewsError, RunResult, run
from .items import NewsItem
from .model import Call, ClaudeScorer, Scored
from .scorecard import score_calls, scorecard_markdown
from .sources import DEFAULT_SOURCES, Source, fetch_all, parse_feed
from .watchlist import rank, watchlist_markdown

__all__ = [
    "Call",
    "ClaudeScorer",
    "DEFAULT_SOURCES",
    "NewsError",
    "NewsItem",
    "RunResult",
    "Scored",
    "Source",
    "fetch_all",
    "parse_feed",
    "rank",
    "run",
    "score_calls",
    "scorecard_markdown",
    "watchlist_markdown",
]

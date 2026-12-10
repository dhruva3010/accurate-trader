"""Leave out exchange filings that cannot carry news, before the model is asked.

NSE publishes over a thousand filings a day. Most are routine notices, and
many others give only their subject line ("has informed the Exchange about
Credit Rating") because the detail is in an attached document that this
agent does not open. Neither kind can support a call, so neither is sent to
the model. Every item left out is counted in the run's report.
"""

from __future__ import annotations

import re

from .items import NewsItem

#: A filing whose subject starts with one of these is routine. Subjects are
#: NSE's own, as seen in its announcement feed on 10 December 2026.
ROUTINE_FILING_SUBJECTS = (
    "declaration of nav",
    "security cover certificate",
    "copy of newspaper publication",
    "confirmation of redemption",
    "statement of value",
    "analyst/investor meet",
    "analysts/institutional investor meet",
    "shareholders meeting",
    "notice of shareholders meeting",
    "esop/esos/esps",
    "trading window",
    "trading plan under pit",
    "certificate under sebi",
    "loss of share certificate",
    "duplicate share certificate",
    "portfolio",
    "noc for refund",
    "amendment to aoa/moa",
    "annual impact report",
    # The exchange asking a company about a move that has already happened.
    "spurt in volume",
    "price movement",
    "clarification - financial results",
    "reply to clarification",
)

_WORD = re.compile(r"[a-z0-9]+")
_FILLER = frozenset(
    "has have had informed inform the exchange exchanges about regarding that this of on in at to for "
    "and or a an is its their held dated date company limited ltd sub para xbrl enclosed attached "
    "intimation please find herewith updates update "
    "january february march april may june july august september october november december".split()
)


def split_filing(summary: str) -> tuple[str, str]:
    """A filing's text and its subject. NSE writes them as ``text |SUBJECT: subject``."""
    body, _, subject = summary.partition("|SUBJECT:")
    return body.strip(), subject.strip()


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if not w.isdigit()}


def skip_reason(item: NewsItem) -> str | None:
    """Why this item is not worth the model's time, or None when it is."""
    if item.kind != "filing":
        return None
    body, subject = split_filing(item.summary)
    lowered = subject.lower()
    if any(lowered.startswith(prefix) for prefix in ROUTINE_FILING_SUBJECTS):
        return "routine filing"
    if not _words(body) - _words(subject) - _words(item.title) - _FILLER:
        return "filing gives only its subject"
    return None

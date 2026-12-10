"""One run of the news agent: read the feeds, score what is new, write the watchlist.

The agent keeps everything in one folder:

* ``calls.csv`` is the journal. Each call is appended with the time it was
  written and is never changed afterwards. The scorecard reads only this.
* ``items.jsonl`` lists every item sent to the model, so no item is sent twice.
* ``runs.csv`` has one line per run, with the model's token use.
* ``watchlist.md`` and ``watchlist.csv`` are rewritten on every run.
* ``sources.json`` is optional and replaces the built-in list of feeds.

Nothing here can place an order. The output is a list for a person to read.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from ..models import MARKET_TZ
from .items import NewsItem
from .model import BATCH_SIZE, Call, ModelError, Scored, Scorer
from .screen import skip_reason
from .sources import Source, fetch_all, load_sources
from .watchlist import rank, watchlist_markdown

#: Items older than this are ignored. Three days covers a weekend.
MAX_AGE_HOURS = 72
#: Most items sent to the model in one run, newest first.
MAX_ITEMS = 600

CALL_COLUMNS = [
    "logged_at", "item_id", "symbol", "direction", "event", "strength", "confidence", "score",
    "kind", "source", "published", "title", "quote", "reason", "url", "model",
]
RUN_COLUMNS = [
    "run_at", "model", "sources", "failed_sources", "fetched", "already_seen", "too_old", "screened_out",
    "over_limit", "sent", "unanswered", "calls", "rejected_calls", "input_tokens", "output_tokens",
    "cache_read_input_tokens", "cache_creation_input_tokens",
]


class NewsError(RuntimeError):
    """The run could not be completed. The message is for the user."""


@dataclass
class RunResult:
    now: pd.Timestamp
    fetched: int = 0
    already_seen: int = 0
    too_old: int = 0
    screened_out: dict[str, int] = field(default_factory=dict)
    over_limit: int = 0
    new_items: list[NewsItem] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    scored: Scored = field(default_factory=Scored)
    calls_logged: int = 0
    stopped_early: str = ""
    watchlist: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list[str] = field(default_factory=list)


def read_calls(folder: Path) -> pd.DataFrame:
    """The journal, with ``logged_at`` as times in MARKET_TZ."""
    path = folder / "calls.csv"
    if not path.exists():
        empty = pd.DataFrame({name: pd.Series(dtype=object) for name in CALL_COLUMNS})
        empty["logged_at"] = pd.Series(dtype=f"datetime64[ns, {MARKET_TZ}]")
        empty["score"] = pd.Series(dtype=float)
        return empty
    calls = pd.read_csv(path, dtype={"symbol": str, "item_id": str}, keep_default_na=False)
    calls["logged_at"] = pd.to_datetime(calls["logged_at"], utc=True).dt.tz_convert(MARKET_TZ)
    calls["score"] = calls["score"].astype(float)
    return calls


def seen_ids(folder: Path) -> set[str]:
    path = folder / "items.jsonl"
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as handle:
        return {json.loads(line)["id"] for line in handle if line.strip()}


def _append_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    fresh = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if fresh:
            writer.writeheader()
        writer.writerows(rows)


def held_symbols(paper_dir: Path | None) -> set[str]:
    """Symbols held in a paper account, read from its ``positions.csv``."""
    if paper_dir is None:
        return set()
    path = Path(paper_dir) / "positions.csv"
    if not path.exists():
        raise NewsError(f"{path} does not exist. Give the folder of a paper account that has been stepped.")
    return set(pd.read_csv(path, dtype={"symbol": str})["symbol"])


def select_new(items: list[NewsItem], seen: set[str], now: pd.Timestamp, result: RunResult,
               max_age_hours: float = MAX_AGE_HOURS, max_items: int = MAX_ITEMS) -> list[NewsItem]:
    """The items worth sending to the model, newest first. Counts what was left out, and why."""
    cutoff = now - pd.Timedelta(hours=max_age_hours)
    chosen: list[NewsItem] = []
    for item in items:
        if item.id in seen:
            result.already_seen += 1
        elif item.published is not None and item.published < cutoff:
            result.too_old += 1
        elif (reason := skip_reason(item)) is not None:
            result.screened_out[reason] = result.screened_out.get(reason, 0) + 1
        else:
            chosen.append(item)
    chosen.sort(key=lambda item: item.published if item.published is not None else now, reverse=True)
    result.over_limit = max(0, len(chosen) - max_items)
    return chosen[:max_items]


def _call_rows(calls: list[Call], items: dict[str, NewsItem], logged_at: pd.Timestamp, model: str) -> list[dict]:
    rows = []
    for call in calls:
        item = items[call.item_id]
        rows.append({
            "logged_at": logged_at.isoformat(timespec="seconds"),
            "item_id": call.item_id,
            "symbol": call.symbol,
            "direction": call.direction,
            "event": call.event,
            "strength": call.strength,
            "confidence": call.confidence,
            "score": round(call.score, 2),
            "kind": item.kind,
            "source": item.source,
            "published": item.published.isoformat(timespec="seconds") if item.published is not None else "",
            "title": item.title,
            "quote": call.quote,
            "reason": call.reason,
            "url": item.url,
            "model": model,
        })
    return rows


def _log(folder: Path, batch: list[NewsItem], scored: Scored, logged_at: pd.Timestamp, model: str) -> None:
    """Append a batch's calls to the journal and its items to the list of items handled."""
    rows = _call_rows(scored.calls, {item.id: item for item in batch}, logged_at, model)
    if rows:
        _append_csv(folder / "calls.csv", CALL_COLUMNS, rows)
    with (folder / "items.jsonl").open("a", encoding="utf-8") as handle:
        for item in batch:
            if item.id in scored.scored_ids or item.id in scored.unanswered_ids:
                record = item.to_json() | {
                    "handled_at": logged_at.isoformat(timespec="seconds"),
                    "outcome": "scored" if item.id in scored.scored_ids else "unanswered",
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _notes(result: RunResult, sources: tuple[Source, ...], model: str, dry_run: bool) -> list[str]:
    notes = [f"Read {result.fetched} items from {len(sources) - len(result.failures)} of {len(sources)} feeds."]
    for name, why in result.failures.items():
        notes.append(f"Feed not read: {name} ({why}).")
    left_out = [f"{result.already_seen} seen in an earlier run", f"{result.too_old} too old"]
    left_out += [f"{count} left out as {reason}" for reason, count in sorted(result.screened_out.items())]
    if result.over_limit:
        left_out.append(f"{result.over_limit} over this run's limit (the newest are sent, the rest wait)")
    notes.append("Not sent to the model: " + ", ".join(left_out) + ".")
    if dry_run:
        notes.append(f"Dry run: {len(result.new_items)} new items were found and none was sent to the model.")
        return notes
    scored = result.scored
    usage = scored.usage
    notes.append(
        f"Sent {len(scored.scored_ids) + len(scored.unanswered_ids)} new items to {model}. "
        f"It made {result.calls_logged} calls. "
        f"{len(scored.rejected)} more calls failed a check and were dropped, and "
        f"{len(scored.unanswered_ids)} items got no usable answer."
    )
    if result.stopped_early:
        notes.append("The run stopped early. " + result.stopped_early)
    if usage:
        notes.append(
            f"Tokens used: {usage.get('input_tokens', 0):,} in, {usage.get('output_tokens', 0):,} out, "
            f"{usage.get('cache_read_input_tokens', 0):,} read from cache, "
            f"{usage.get('cache_creation_input_tokens', 0):,} written to cache."
        )
    return notes


def run(
    folder: Path,
    scorer: Scorer,
    symbols: dict[str, str],
    now: Callable[[], pd.Timestamp] | None = None,
    sources: tuple[Source, ...] | None = None,
    fetch: Callable[[tuple[Source, ...]], tuple[list[NewsItem], dict[str, str]]] = fetch_all,
    held: set[str] | None = None,
    max_age_hours: float = MAX_AGE_HOURS,
    max_items: int = MAX_ITEMS,
    dry_run: bool = False,
) -> RunResult:
    """Fetch, score and log, then rewrite the watchlist. Returns what happened.

    With ``dry_run`` the feeds are read and screened but the model is not
    called and nothing is logged, which shows what a real run would send.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    clock = now or (lambda: pd.Timestamp.now(tz=MARKET_TZ))
    started = clock()
    result = RunResult(now=started)
    sources = sources if sources is not None else load_sources(folder / "sources.json")

    items, result.failures = fetch(sources)
    result.fetched = len(items)
    if not items and result.failures:
        raise NewsError("No feed could be read: " + "; ".join(f"{k}: {v}" for k, v in result.failures.items()))
    result.new_items = select_new(items, seen_ids(folder), started, result, max_age_hours, max_items)

    if not dry_run:
        # Score and log one batch at a time, so a failure part of the way through
        # keeps what was already paid for, and the rest is picked up by the next run.
        for start in range(0, len(result.new_items), BATCH_SIZE):
            batch = result.new_items[start:start + BATCH_SIZE]
            try:
                scored = scorer.score(batch, symbols, started)
            except ModelError as exc:
                if start == 0:
                    raise NewsError(str(exc)) from exc
                result.stopped_early = f"{exc} {len(result.new_items) - start} items were left for the next run."
                break
            _log(folder, batch, scored, clock(), scorer.model)
            result.scored.merge(scored)
            result.calls_logged += len(scored.calls)

    result.notes = _notes(result, sources, scorer.model, dry_run)
    finished = clock()
    result.watchlist = rank(read_calls(folder), finished, held)
    (folder / "watchlist.md").write_text(
        watchlist_markdown(result.watchlist, finished, symbols, result.notes), encoding="utf-8"
    )
    result.watchlist.to_csv(folder / "watchlist.csv", index=False)
    if not dry_run:
        usage = result.scored.usage
        _append_csv(folder / "runs.csv", RUN_COLUMNS, [{
            "run_at": started.isoformat(timespec="seconds"),
            "model": scorer.model,
            "sources": len(sources),
            "failed_sources": len(result.failures),
            "fetched": result.fetched,
            "already_seen": result.already_seen,
            "too_old": result.too_old,
            "screened_out": sum(result.screened_out.values()),
            "over_limit": result.over_limit,
            "sent": len(result.scored.scored_ids) + len(result.scored.unanswered_ids),
            "unanswered": len(result.scored.unanswered_ids),
            "calls": result.calls_logged,
            "rejected_calls": len(result.scored.rejected),
            **{name: usage.get(name, 0) for name in RUN_COLUMNS[-4:]},
        }])
    return result

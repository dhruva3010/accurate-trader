import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from accurate_trader.cli import main
from accurate_trader.data import CandleStore
from accurate_trader.models import Interval
from accurate_trader.news import ClaudeScorer, NewsError, NewsItem, Scored, Source, fetch_all, parse_feed, rank, run
from accurate_trader.news.agent import held_symbols, read_calls, seen_ids
from accurate_trader.news.items import clean_text, shorten
from accurate_trader.news.model import Call, ModelError, check_calls, quote_in_item, system_prompt, user_message
from accurate_trader.news.scorecard import GATE_CALLS, calls_ahead, entry_position, gate, score_calls, scorecard_markdown, summarise
from accurate_trader.news.screen import skip_reason
from accurate_trader.news.sources import load_sources, parse_time
from accurate_trader.news.watchlist import last_open, watchlist_markdown

TZ = "Asia/Kolkata"
NSE = Source("NSE announcements", "https://example.test/nse.xml", "filing")
PAPER = Source("Daily Paper markets", "https://example.test/markets.rss", "news")
SYMBOLS = {"ACME": "Acme Industries Limited", "BOLT": "Bolt Motors Limited", "CASK": "Cask Breweries Limited"}

# The layout of NSE's announcement feed: company in the title, text and subject
# in the description, a local time with no zone, and often no link.
NSE_FEED = """<rss version="2.0"><channel><title>NSE News - Latest Announcements</title>
<item><title>Acme Industries Limited</title><link>https://example.test/corporate/ACME_order.pdf</link>
<description>Acme Industries Limited has informed the Exchange about receipt of an order worth Rs 900 crore from a state utility |SUBJECT: Bagging/Receiving of orders/contracts</description>
<pubDate>10-Dec-2026 18:30:05</pubDate></item>
<item><title>Bolt Motors Limited</title><link></link>
<description>Bolt Motors Limited has informed the Exchange about Credit Rating |SUBJECT: Credit Rating</description>
<pubDate>10-Dec-2026 18:20:00</pubDate></item>
<item><title>Bolt Motors Limited</title><link></link>
<description>Bolt Motors Limited has informed the Exchange regarding Outcome of Board Meeting held on December 10, 2026. |SUBJECT: Outcome of Board Meeting</description>
<pubDate>10-Dec-2026 18:10:00</pubDate></item>
<item><title>Cask Liquid Fund</title><link></link>
<description>Cask Liquid Fund has informed the Exchange about NAV |SUBJECT: Declaration of NAV</description>
<pubDate>10-Dec-2026 18:00:00</pubDate></item>
<item><title>Cask Breweries Limited</title><link></link>
<description>Significant movement in price has been observed in Cask Breweries Limited. The Exchange has written to the company. |SUBJECT: Price movement</description>
<pubDate>10-Dec-2026 17:00:00</pubDate></item>
</channel></rss>"""

PAPER_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:media="http://search.yahoo.com/mrss/"><channel><title>Markets</title>
<item><title><![CDATA[Cask Breweries recalls its largest brand after contamination found]]></title>
<link><![CDATA[https://example.test/markets/cask-recall.html]]></link>
<description><![CDATA[<img src="x.jpg"/> The brewer said it will recall its largest brand in four states &amp; halt production at two plants.]]></description>
<pubDate>Thu, 10 Dec 2026 20:15:00 +0530</pubDate></item>
<item><title>Sensex ends 600 points lower as IT stocks slide</title>
<link>https://example.test/markets/wrap.html</link>
<description>Benchmarks fell for a second day.</description>
<pubDate>Thu, 10 Dec 2026 10:30:00 GMT</pubDate></item>
<item><title></title><link>https://example.test/markets/untitled.html</link></item>
</channel></rss>"""

ATOM_FEED = """<feed xmlns="http://www.w3.org/2005/Atom"><title>t</title>
<entry><title>Bolt Motors wins export order</title><link href="https://example.test/a/1"/>
<summary>Bolt Motors said it won an export order.</summary><updated>2026-12-10T14:00:00Z</updated></entry></feed>"""


def at(text):
    return pd.Timestamp(text, tz=TZ)


def item(id="i1", title="Acme Industries wins Rs 900 crore order", summary="The order is from a state utility.",
         kind="news", source="Daily Paper markets", published="2026-12-10 18:00", url="https://example.test/1"):
    return NewsItem(id, source, kind, at(published) if published else None, title, summary, url)


def call(**changes):
    values = dict(item_id="i1", symbol="ACME", event="order_win", direction="up", strength=2,
                  confidence="high", quote="wins Rs 900 crore order", reason="A large order.")
    return Call(**(values | changes))


# ---- reading feeds ----------------------------------------------------


def test_nse_feed_is_parsed_with_local_times_and_distinct_ids():
    items = parse_feed(NSE_FEED, NSE)
    assert [i.title for i in items][:2] == ["Acme Industries Limited", "Bolt Motors Limited"]
    assert items[0].published == at("2026-12-10 18:30:05")
    assert items[0].kind == "filing" and items[0].url.endswith("ACME_order.pdf")
    assert "|SUBJECT: Bagging/Receiving of orders/contracts" in items[0].summary
    # Two filings by one company with no link must not share an id.
    assert items[1].url == "" and items[2].url == ""
    assert len({i.id for i in items}) == len(items)


def test_newspaper_feed_strips_markup_converts_time_and_skips_untitled_entries():
    items = parse_feed(PAPER_FEED, PAPER)
    assert len(items) == 2
    assert items[0].title == "Cask Breweries recalls its largest brand after contamination found"
    assert items[0].summary == ("The brewer said it will recall its largest brand in four states & "
                                "halt production at two plants.")
    assert items[0].url == "https://example.test/markets/cask-recall.html"
    assert items[1].published == at("2026-12-10 16:00")  # 10:30 GMT


def test_atom_feed_is_parsed():
    (entry,) = parse_feed(ATOM_FEED, PAPER)
    assert entry.url == "https://example.test/a/1"
    assert entry.published == at("2026-12-10 19:30")
    assert entry.summary == "Bolt Motors said it won an export order."


def test_parse_time_handles_missing_and_unreadable_dates():
    assert parse_time(None) is None
    assert parse_time("") is None
    assert parse_time("sometime soon") is None
    assert parse_time("10-Dec-2026 09:00:00") == at("2026-12-10 09:00")


def test_same_article_in_two_feeds_is_kept_once():
    other = Source("Daily Paper companies", "https://example.test/companies.rss", "news")
    feeds = {PAPER.url: PAPER_FEED, other.url: PAPER_FEED}
    items, failures = fetch_all([PAPER, other], fetch_one=lambda s, _: parse_feed(feeds[s.url], s))
    assert len(items) == 2 and not failures
    assert {i.source for i in items} == {"Daily Paper markets"}


def test_a_failing_feed_does_not_stop_the_others():
    def fetch_one(source, _):
        if source is NSE:
            raise RuntimeError("HTTP 403")
        return parse_feed(PAPER_FEED, source)

    items, failures = fetch_all([NSE, PAPER], fetch_one=fetch_one)
    assert len(items) == 2
    assert failures == {"NSE announcements": "HTTP 403"}


def test_broken_xml_is_reported_as_a_failure():
    items, failures = fetch_all([PAPER], fetch_one=lambda s, _: parse_feed("<rss><channel>", s))
    assert items == [] and "Daily Paper markets" in failures


def test_text_helpers():
    assert clean_text("<p>Profit &amp;amp; loss<br/>rose</p>") == "Profit & loss rose"
    assert clean_text(None) == ""
    long = "word " * 500
    assert shorten(long).endswith("[cut]") and len(shorten(long)) < 1300
    assert shorten("short") == "short"


def test_sources_file_replaces_the_defaults(tmp_path):
    assert len(load_sources(tmp_path / "sources.json")) >= 5
    (tmp_path / "sources.json").write_text(json.dumps(
        [{"name": "Mine", "url": "https://example.test/f.xml", "kind": "news"}]), encoding="utf-8")
    assert load_sources(tmp_path / "sources.json") == (Source("Mine", "https://example.test/f.xml", "news"),)
    (tmp_path / "sources.json").write_text(json.dumps(
        [{"name": "Bad", "url": "http://example.test/f.xml", "kind": "news"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_sources(tmp_path / "sources.json")


# ---- screening filings ------------------------------------------------


def test_screen_drops_routine_and_empty_filings_and_keeps_the_rest():
    order, rating, board, nav, price = parse_feed(NSE_FEED, NSE)
    assert skip_reason(order) is None
    assert skip_reason(rating) == "filing gives only its subject"
    assert skip_reason(board) == "filing gives only its subject"
    assert skip_reason(nav) == "routine filing"
    assert skip_reason(price) == "routine filing"


def test_screen_never_drops_newspaper_items():
    assert all(skip_reason(i) is None for i in parse_feed(PAPER_FEED, PAPER))


# ---- checking the model's calls ---------------------------------------


def raw_call(**changes):
    values = {"item": 1, "symbol": "ACME", "event": "order_win", "direction": "up", "strength": 2,
              "confidence": "high", "quote": "wins Rs 900 crore order", "reason": "A large order."}
    return values | changes


def test_a_good_call_passes_the_checks():
    calls, rejected = check_calls([raw_call()], [item()], SYMBOLS)
    assert rejected == []
    assert calls == [call()]
    assert calls[0].score == pytest.approx(2.0)


def test_calls_that_fail_a_check_are_dropped_with_a_reason():
    raws = [
        raw_call(symbol="NOPE"),
        raw_call(quote="profit doubled on strong demand"),
        raw_call(item=7),
        raw_call(strength=9),
        raw_call(quote="order"),  # too short to be evidence
    ]
    calls, rejected = check_calls(raws, [item()], SYMBOLS)
    assert calls == []
    assert [why for _, why in rejected] == [
        "symbol 'NOPE' is not on the list",
        "quote for ACME is not in the item",
        "call names item 7, which was not in the batch",
        "call on ACME has a value outside the allowed ones",
        "quote for ACME is not in the item",
    ]


def test_quote_check_ignores_case_spacing_and_quote_marks():
    it = item(title="Acme says ‘record’ order   book", summary="")
    assert quote_in_item("acme says 'record' order book.", it)
    assert not quote_in_item("acme says record profit", it)


def test_a_repeated_call_on_one_item_is_kept_once_and_down_scores_negative():
    calls, _ = check_calls([raw_call(), raw_call(reason="again")], [item()], SYMBOLS)
    assert len(calls) == 1
    assert call(direction="down", strength=3, confidence="low").score == pytest.approx(-1.2)


def test_prompt_lists_symbols_in_a_fixed_order_and_message_numbers_the_items():
    prompt = system_prompt({"BOLT": "Bolt Motors Limited", "ACME": "Acme Industries Limited"})
    assert prompt.endswith("ACME: Acme Industries Limited\nBOLT: Bolt Motors Limited")
    message = user_message([item(), item(id="i2", title="Second", published=None)], at("2026-12-10 21:00"))
    rows = json.loads(message.split("\n\n", 1)[1])
    assert [r["item"] for r in rows] == [1, 2]
    assert rows[0]["published"] == "2026-12-10 18:00" and rows[1]["published"] == "unknown"
    assert "id" not in rows[0]


# ---- the Claude scorer, with a stand-in for the API -------------------


class FakeMessages:
    """Answers like ``client.beta.messages``. ``plan`` maps a batch size to a response or an error."""

    def __init__(self, respond):
        self.respond = respond
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.respond(kwargs)


def fake_client(respond):
    messages = FakeMessages(respond)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def answer(calls, stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="thinking", thinking=""),
                 SimpleNamespace(type="text", text=json.dumps({"calls": calls}))],
        usage=SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=5,
                              cache_creation_input_tokens=None),
    )


def sent_items(kwargs):
    return json.loads(kwargs["messages"][0]["content"].split("\n\n", 1)[1])


def test_scorer_sends_batches_and_returns_checked_calls():
    items = [item(id=f"i{n}", title=f"Acme Industries wins Rs 900 crore order {n}") for n in range(5)]
    client, messages = fake_client(lambda kw: answer(
        [raw_call(item=1, quote=sent_items(kw)[0]["title"])]))
    scored = ClaudeScorer(client=client, batch_size=2).score(items, SYMBOLS, at("2026-12-10 21:00"))

    assert [len(sent_items(r)) for r in messages.requests] == [2, 2, 1]
    assert [c.item_id for c in scored.calls] == ["i0", "i2", "i4"]
    assert scored.scored_ids == {i.id for i in items} and not scored.unanswered_ids
    assert scored.usage == {"input_tokens": 300, "output_tokens": 60, "cache_read_input_tokens": 15,
                            "cache_creation_input_tokens": 0}

    request = messages.requests[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert request["fallbacks"] == "default" and request["betas"] == ["server-side-fallback-2026-07-01"]
    assert request["system"][0]["cache_control"] == {"type": "ephemeral"}
    # The cached part must be identical on every request.
    assert len({r["system"][0]["text"] for r in messages.requests}) == 1
    assert "thinking" not in request and "temperature" not in request


def test_a_refused_batch_is_split_until_the_refused_item_is_found():
    items = [item(id=f"i{n}", title=f"Acme Industries wins Rs 900 crore order {n}") for n in range(4)]

    def respond(kwargs):
        rows = sent_items(kwargs)
        if any(r["title"].endswith("order 2") for r in rows):
            return SimpleNamespace(stop_reason="refusal", content=[], usage=SimpleNamespace(input_tokens=1, output_tokens=0))
        return answer([])

    client, messages = fake_client(respond)
    scored = ClaudeScorer(client=client, batch_size=4).score(items, SYMBOLS, at("2026-12-10 21:00"))
    assert scored.unanswered_ids == {"i2"}
    assert scored.scored_ids == {"i0", "i1", "i3"}
    assert [len(sent_items(r)) for r in messages.requests] == [4, 2, 2, 1, 1]


def test_an_unreadable_or_cut_off_answer_counts_as_unanswered():
    garbled = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="not json")],
                              usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    client, _ = fake_client(lambda kw: garbled)
    assert ClaudeScorer(client=client).score([item()], SYMBOLS, at("2026-12-10 21:00")).unanswered_ids == {"i1"}
    client, _ = fake_client(lambda kw: answer([raw_call()], stop_reason="max_tokens"))
    scored = ClaudeScorer(client=client).score([item()], SYMBOLS, at("2026-12-10 21:00"))
    assert scored.unanswered_ids == {"i1"} and scored.calls == []


def test_api_errors_become_messages_for_the_user():
    import anthropic
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    def raising(exc):
        def respond(kwargs):
            raise exc
        return fake_client(respond)[0]

    unauthorised = anthropic.AuthenticationError(
        "invalid x-api-key", response=httpx2.Response(401, request=request), body=None)
    with pytest.raises(ModelError, match="ANTHROPIC_API_KEY"):
        ClaudeScorer(client=raising(unauthorised)).score([item()], SYMBOLS, at("2026-12-10 21:00"))
    with pytest.raises(ModelError, match="Could not reach"):
        ClaudeScorer(client=raising(anthropic.APIConnectionError(request=request))).score(
            [item()], SYMBOLS, at("2026-12-10 21:00"))
    missing = TypeError('"Could not resolve authentication method. Expected one of api_key..."')
    with pytest.raises(ModelError, match="No Anthropic API key"):
        ClaudeScorer(client=raising(missing)).score([item()], SYMBOLS, at("2026-12-10 21:00"))
    with pytest.raises(TypeError, match="unrelated"):
        ClaudeScorer(client=raising(TypeError("unrelated bug"))).score([item()], SYMBOLS, at("2026-12-10 21:00"))


@pytest.mark.parametrize("config_dir", [None, "/nonexistent"])
def test_no_key_gives_a_clear_error_without_any_network(monkeypatch, config_dir):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", "/nonexistent")
    if config_dir:
        monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", config_dir)
    with pytest.raises(ModelError, match="ANTHROPIC_API_KEY"):
        ClaudeScorer().score([item()], SYMBOLS, at("2026-12-10 21:00"))


# ---- a whole run ------------------------------------------------------


class ScriptedScorer:
    """Stands in for the model: makes the calls it is told to, for items whose title matches."""

    model = "scripted"

    def __init__(self, script, unanswered=()):
        self.script = script  # {words in title: (symbol, direction, strength, confidence, event)}
        self.unanswered = unanswered
        self.batches = []

    def score(self, items, symbols, now):
        self.batches.append([i.id for i in items])
        scored = Scored(usage={"input_tokens": 10 * len(items), "output_tokens": 3})
        for it in items:
            if any(words in it.title for words in self.unanswered):
                scored.unanswered_ids.add(it.id)
                continue
            scored.scored_ids.add(it.id)
            for words, (symbol, direction, strength, confidence, event) in self.script.items():
                if words in it.text:
                    scored.calls.append(Call(it.id, symbol, event, direction, strength, confidence,
                                             quote=words, reason=f"{words} matters."))
        return scored


def feeds(*pairs):
    def fetch(sources):
        items = {}
        for source, text in pairs:
            for it in parse_feed(text, source):
                items.setdefault(it.id, it)
        return list(items.values()), {}
    return fetch


SCRIPT = {
    "order worth Rs 900 crore": ("ACME", "up", 2, "high", "order_win"),
    "recall its largest brand": ("CASK", "down", 3, "medium", "operations"),
}


def clock(*times):
    ticks = iter(times)
    last = [None]

    def now():
        try:
            last[0] = at(next(ticks))
        except StopIteration:
            pass
        return last[0]
    return now


def test_run_logs_calls_writes_the_watchlist_and_never_rescored_an_item(tmp_path):
    folder = tmp_path / "news"
    scorer = ScriptedScorer(SCRIPT)
    fetch = feeds((NSE, NSE_FEED), (PAPER, PAPER_FEED))
    result = run(folder, scorer, SYMBOLS, now=clock("2026-12-10 21:00", "2026-12-10 21:02"),
                 sources=(NSE, PAPER), fetch=fetch, held={"CASK"})

    assert result.fetched == 7
    assert result.screened_out == {"filing gives only its subject": 2, "routine filing": 2}
    assert len(result.new_items) == 3 and result.calls_logged == 2
    # Newest first.
    assert [i.title[:4] for i in result.new_items] == ["Cask", "Acme", "Sens"]

    calls = read_calls(folder)
    assert list(calls["symbol"]) == ["CASK", "ACME"]
    assert list(calls["score"]) == [pytest.approx(-2.1), pytest.approx(2.0)]
    assert calls["logged_at"].iloc[0] == at("2026-12-10 21:02")  # when written, not when the run began
    assert list(calls["kind"]) == ["news", "filing"]
    assert seen_ids(folder) == {i.id for i in result.new_items}

    page = (folder / "watchlist.md").read_text(encoding="utf-8")
    assert "## May rise (1)" in page and "## May fall (1)" in page
    assert "**ACME** Acme Industries Limited" in page
    assert "**CASK** Cask Breweries Limited (held in the paper account)" in page
    assert "**Held in the paper account and called down:** CASK." in page
    assert "places no orders" in page
    assert "2 left out as routine filing" in page
    assert list(pd.read_csv(folder / "watchlist.csv")["symbol"]) == ["CASK", "ACME"]

    # A second run sees the same feeds and sends nothing.
    again = run(folder, scorer, SYMBOLS, now=clock("2026-12-10 22:00"), sources=(NSE, PAPER), fetch=fetch)
    assert again.already_seen == 3 and again.new_items == [] and len(scorer.batches) == 1
    assert len(read_calls(folder)) == 2
    assert len(again.watchlist) == 2  # the earlier calls are still on the list
    runs = pd.read_csv(folder / "runs.csv")
    assert list(runs["sent"]) == [3, 0] and list(runs["calls"]) == [2, 0]
    assert runs["input_tokens"].iloc[0] == 30


def test_old_items_are_ignored_and_the_limit_keeps_the_newest(tmp_path):
    scorer = ScriptedScorer({})
    fetch = feeds((NSE, NSE_FEED), (PAPER, PAPER_FEED))
    result = run(tmp_path, scorer, SYMBOLS, now=clock("2026-12-14 21:00"), sources=(NSE, PAPER), fetch=fetch)
    assert result.too_old == 7 and result.new_items == []

    result = run(tmp_path, scorer, SYMBOLS, now=clock("2026-12-10 21:00"), sources=(NSE, PAPER), fetch=fetch,
                 max_items=1)
    assert result.over_limit == 2
    assert [i.title[:4] for i in result.new_items] == ["Cask"]


def test_unanswered_items_are_recorded_and_not_sent_again(tmp_path):
    scorer = ScriptedScorer(SCRIPT, unanswered=("Sensex",))
    fetch = feeds((PAPER, PAPER_FEED))
    result = run(tmp_path, scorer, SYMBOLS, now=clock("2026-12-10 21:00"), sources=(PAPER,), fetch=fetch)
    assert len(result.scored.unanswered_ids) == 1
    rows = [json.loads(line) for line in (tmp_path / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(r["outcome"] for r in rows) == ["scored", "unanswered"]
    assert run(tmp_path, scorer, SYMBOLS, now=clock("2026-12-10 22:00"), sources=(PAPER,), fetch=fetch).new_items == []


def test_dry_run_calls_no_model_and_logs_nothing(tmp_path):
    scorer = ScriptedScorer(SCRIPT)
    result = run(tmp_path, scorer, SYMBOLS, now=clock("2026-12-10 21:00"), sources=(PAPER,),
                 fetch=feeds((PAPER, PAPER_FEED)), dry_run=True)
    assert len(result.new_items) == 2 and scorer.batches == []
    assert not (tmp_path / "calls.csv").exists() and not (tmp_path / "items.jsonl").exists()
    assert not (tmp_path / "runs.csv").exists()
    assert any("Dry run" in note for note in result.notes)


def test_a_model_failure_logs_nothing_so_the_items_are_tried_again(tmp_path):
    class Broken:
        model = "broken"

        def score(self, items, symbols, now):
            raise ModelError("Anthropic did not accept the API key.")

    fetch = feeds((PAPER, PAPER_FEED))
    with pytest.raises(NewsError, match="API key"):
        run(tmp_path, Broken(), SYMBOLS, now=clock("2026-12-10 21:00"), sources=(PAPER,), fetch=fetch)
    assert seen_ids(tmp_path) == set()
    assert len(run(tmp_path, ScriptedScorer(SCRIPT), SYMBOLS, now=clock("2026-12-10 21:05"),
                   sources=(PAPER,), fetch=fetch).new_items) == 2


def test_a_failure_part_way_keeps_the_batches_already_scored(tmp_path, monkeypatch):
    from accurate_trader.news import agent

    monkeypatch.setattr(agent, "BATCH_SIZE", 1)

    class FailsOnSecond(ScriptedScorer):
        def score(self, items, symbols, now):
            if len(self.batches) == 1:
                raise ModelError("Anthropic's rate limit was still in force after retries.")
            return super().score(items, symbols, now)

    fetch = feeds((NSE, NSE_FEED), (PAPER, PAPER_FEED))
    result = run(tmp_path, FailsOnSecond(SCRIPT), SYMBOLS, now=clock("2026-12-10 21:00"),
                 sources=(NSE, PAPER), fetch=fetch)
    assert result.calls_logged == 1 and list(read_calls(tmp_path)["symbol"]) == ["CASK"]
    assert "2 items were left for the next run" in result.stopped_early
    assert any("stopped early" in note for note in result.notes)
    assert pd.read_csv(tmp_path / "runs.csv")["sent"].iloc[0] == 1
    # The next run sends only the two that were left.
    later = run(tmp_path, ScriptedScorer(SCRIPT), SYMBOLS, now=clock("2026-12-10 21:30"),
                sources=(NSE, PAPER), fetch=fetch)
    assert len(later.new_items) == 2 and list(read_calls(tmp_path)["symbol"]) == ["CASK", "ACME"]


def test_run_fails_clearly_when_no_feed_can_be_read(tmp_path):
    with pytest.raises(NewsError, match="No feed could be read"):
        run(tmp_path, ScriptedScorer({}), SYMBOLS, now=clock("2026-12-10 21:00"), sources=(PAPER,),
            fetch=lambda sources: ([], {"Daily Paper markets": "HTTP 503"}))


def test_held_symbols_reads_a_paper_account(tmp_path):
    assert held_symbols(None) == set()
    (tmp_path / "positions.csv").write_text("symbol,product,qty\nACME,D,5\nM&M,D,1\n", encoding="utf-8")
    assert held_symbols(tmp_path) == {"ACME", "M&M"}
    with pytest.raises(NewsError):
        held_symbols(tmp_path / "missing")


# ---- ranking ----------------------------------------------------------


def journal(rows):
    """A journal frame from (logged_at, symbol, direction, score, event, item_id, kind) rows."""
    frame = pd.DataFrame(rows, columns=["logged_at", "symbol", "direction", "score", "event", "item_id", "kind"])
    frame["logged_at"] = pd.to_datetime(frame["logged_at"]).dt.tz_localize(TZ)
    for name in ("reason", "quote", "title", "url"):
        frame[name] = name + " " + frame["item_id"]
    return frame


def test_last_open_skips_weekends_and_the_time_before_the_bell():
    assert last_open(at("2026-12-10 21:00")) == at("2026-12-10 09:15")  # Thursday evening
    assert last_open(at("2026-12-11 08:30")) == at("2026-12-10 09:15")  # Friday before the open
    assert last_open(at("2026-12-11 09:15")) == at("2026-12-11 09:15")
    assert last_open(at("2026-12-14 08:30")) == at("2026-12-11 09:15")  # Monday morning looks back to Friday


def test_rank_counts_a_repeated_story_once_nets_directions_and_orders_by_size():
    calls = journal([
        ("2026-12-10 18:00", "ACME", "up", 2.0, "order_win", "a1", "filing"),
        ("2026-12-10 19:00", "ACME", "up", 1.4, "order_win", "a2", "news"),   # the same story again
        ("2026-12-10 19:30", "ACME", "up", 0.7, "rating", "a3", "news"),      # a second reason
        ("2026-12-10 20:00", "BOLT", "down", -3.0, "legal", "b1", "news"),
        ("2026-12-10 20:00", "CASK", "up", 1.0, "results", "c1", "news"),
        ("2026-12-10 20:30", "CASK", "down", -1.0, "guidance", "c2", "news"),  # cancels out
        ("2026-12-10 08:00", "BOLT", "up", 3.0, "results", "b0", "news"),      # before the last open
        ("2026-12-01 20:00", "ACME", "up", 3.0, "results", "a0", "news"),      # over a week ago
    ])
    table = rank(calls, at("2026-12-10 21:00"), held={"BOLT"})
    assert list(table["symbol"]) == ["BOLT", "ACME"]
    bolt, acme = table.iloc[0], table.iloc[1]
    assert (bolt["direction"], bolt["score"], bolt["week"], bool(bolt["held"])) == ("down", -3.0, 0.0, True)
    assert (acme["direction"], acme["score"], acme["items"]) == ("up", 2.7, 3)
    assert acme["events"] == "order_win, rating"
    assert acme["reason"] == "reason a1"  # the strongest call explains the row
    assert acme["week"] == 2.7


def test_week_column_adds_up_news_that_builds_over_several_days():
    calls = journal([
        ("2026-12-08 20:00", "ACME", "up", 1.0, "order_win", "a1", "news"),
        ("2026-12-09 20:00", "ACME", "up", 1.0, "order_win", "a2", "news"),
        ("2026-12-10 20:00", "ACME", "up", 1.0, "order_win", "a3", "news"),
    ])
    table = rank(calls, at("2026-12-10 21:00"))
    assert table.iloc[0]["score"] == 1.0 and table.iloc[0]["week"] == 3.0


def test_empty_journal_gives_an_empty_list_and_a_readable_page(tmp_path):
    table = rank(read_calls(tmp_path), at("2026-12-10 21:00"))
    assert table.empty
    page = watchlist_markdown(table, at("2026-12-10 21:00"), {}, ["Read 0 items."])
    assert "## May rise (0)" in page and "None." in page and "Evidence" not in page


def test_page_counts_every_stock_when_it_shows_only_the_strongest():
    now = at("2026-12-10 21:00")
    rows = [("2026-12-10 20:00", f"UP{n}", "up", 1.0 + n, "order_win", f"u{n}", "news") for n in range(4)]
    rows.append(("2026-12-10 20:00", "DOWN", "down", -1.0, "legal", "d0", "news"))
    table = rank(journal(rows), now)
    page = watchlist_markdown(table, now, {}, [], top_n=3)
    assert "## May rise (4)" in page and "## May fall (1)" in page
    assert "These are the 3 strongest of 4. The other 1 is in watchlist.csv." in page
    assert page.count("strongest of") == 1  # the short list has no such line
    assert "**UP3**" in page and "**UP0**" not in page  # the weakest is the one left off


# ---- the scorecard ----------------------------------------------------

SESSIONS = pd.DatetimeIndex(
    ["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"], tz=TZ, name="ts")


def candles(opens, closes, index=SESSIONS):
    opens, closes = np.array(opens, dtype=float), np.array(closes, dtype=float)
    return pd.DataFrame({"open": opens, "high": np.maximum(opens, closes), "low": np.minimum(opens, closes),
                         "close": closes, "volume": 1000.0, "oi": 0.0}, index=index[: len(opens)])


FLAT = candles([100] * 7, [100] * 7)


def test_entry_is_the_first_session_that_opens_after_the_call_was_logged():
    assert entry_position(at("2026-12-10 08:30"), SESSIONS) == 0   # before the bell: that day's open
    assert entry_position(at("2026-12-10 09:15"), SESSIONS) == 1   # at the bell is too late
    assert entry_position(at("2026-12-10 21:00"), SESSIONS) == 1
    assert entry_position(at("2026-12-12 12:00"), SESSIONS) == 2   # Saturday: Monday's open
    assert entry_position(at("2026-12-18 10:00"), SESSIONS) is None  # no later session yet


def test_scores_are_open_to_close_returns_against_the_benchmark():
    calls = journal([("2026-12-10 21:00", "ACME", "up", 2.0, "order_win", "a1", "filing"),
                     ("2026-12-10 21:00", "BOLT", "down", -1.0, "legal", "b1", "news")])
    # Entry is 11 Dec. ACME opens at 100 and closes 102, 105 (3 sessions) and 110 (5 sessions).
    stock = {"ACME": candles([90, 100, 103, 104, 106, 108, 111], [99, 102, 104, 105, 107, 110, 112]),
             "BOLT": candles([50, 50, 50, 50, 50, 50, 50], [50, 49, 51, 52, 50, 50, 50])}
    bench = candles([200, 200, 201, 202, 203, 204, 205], [200, 202, 202, 204, 204, 204, 206])
    scores = score_calls(calls, stock.__getitem__, bench).set_index("symbol")

    acme = scores.loc["ACME"]
    assert acme["entry_date"] == "2026-12-11"
    assert acme["ret_1"] == pytest.approx(0.02) and acme["bench_1"] == pytest.approx(0.01)
    assert acme["edge_1"] == pytest.approx(0.01)
    assert acme["edge_3"] == pytest.approx(0.05 - 0.02)
    assert acme["edge_5"] == pytest.approx(0.10 - 0.02)
    # A down call earns when the stock does worse than the benchmark.
    bolt = scores.loc["BOLT"]
    assert bolt["edge_1"] == pytest.approx(-(-0.02 - 0.01))
    assert bolt["edge_3"] == pytest.approx(-(0.04 - 0.02))


def test_a_call_is_never_credited_with_a_move_before_it_was_logged():
    # The stock jumped 20% on the day of the news. The call was logged that evening.
    calls = journal([("2026-12-10 21:00", "ACME", "up", 3.0, "results", "a1", "news")])
    stock = candles([100, 120, 120, 120, 120, 120, 120], [120, 120, 120, 120, 120, 120, 120])
    scores = score_calls(calls, lambda s: stock, FLAT)
    assert scores.iloc[0]["edge_1"] == pytest.approx(0.0)
    assert scores.iloc[0]["edge_5"] == pytest.approx(0.0)


def test_calls_wait_until_their_candles_exist():
    calls = journal([("2026-12-16 21:00", "ACME", "up", 2.0, "order_win", "a1", "news"),   # entry 17 Dec
                     ("2026-12-18 21:00", "ACME", "up", 2.0, "order_win", "a2", "news"),   # no session yet
                     ("2026-12-10 21:00", "BOLT", "up", 2.0, "order_win", "b1", "news")])  # stock has no candles
    stock = {"ACME": candles([100] * 7, [101] * 7), "BOLT": candles([], [])}
    scores = score_calls(calls, stock.__getitem__, FLAT)
    assert list(scores["symbol"]) == ["BOLT", "ACME"]  # the 18 Dec call has no row until a session follows it
    acme = scores[scores["symbol"] == "ACME"].iloc[0]
    assert acme["edge_1"] == pytest.approx(0.01)
    assert np.isnan(acme["edge_3"]) and np.isnan(acme["edge_5"])
    assert scores[scores["symbol"] == "BOLT"][["edge_1", "edge_3", "edge_5"]].isna().all(axis=None)


def test_calls_for_one_session_are_netted_like_the_watchlist():
    calls = journal([("2026-12-10 18:00", "ACME", "up", 2.0, "order_win", "a1", "filing"),
                     ("2026-12-10 19:00", "ACME", "up", 1.4, "order_win", "a2", "news"),
                     ("2026-12-10 20:00", "ACME", "down", -0.4, "legal", "a3", "news"),
                     ("2026-12-10 20:00", "CASK", "up", 1.0, "results", "c1", "news"),
                     ("2026-12-10 20:30", "CASK", "down", -1.0, "guidance", "c2", "news")])
    scores = score_calls(calls, lambda s: FLAT, FLAT)
    assert len(scores) == 1
    row = scores.iloc[0]
    assert (row["symbol"], row["direction"], row["score"], row["kind"]) == ("ACME", "up", 1.6, "filing")


def test_summary_gate_and_page():
    rng = np.random.default_rng(0)
    count = GATE_CALLS + 10
    edges = rng.normal(0.004, 0.02, count)
    scores = pd.DataFrame({"entry_date": "2026-12-11", "symbol": [f"S{n}" for n in range(count)],
                           "direction": ["up", "down"] * (count // 2), "score": 1.0,
                           "kind": ["filing", "news"] * (count // 2), "logged_at": at("2026-12-10 21:00"),
                           **{f"{name}_{n}": edges for n in (1, 3, 5) for name in ("ret", "bench", "edge")}})
    summary = summarise(scores)
    everything = summary[(summary["group"] == "All calls") & (summary["sessions"] == 3)].iloc[0]
    assert everything["scored"] == count
    assert everything["edge_pct"] == pytest.approx(100 * edges.mean())
    assert everything["right_pct"] == pytest.approx(100 * (edges > 0).mean())
    assert everything["t"] == pytest.approx(edges.mean() / (edges.std(ddof=1) / np.sqrt(count)))
    assert summary[(summary["group"] == "Called up")]["scored"].iloc[0] == count // 2
    met, sentence = gate(summary)
    assert met and "Met." in sentence

    few = scores.head(20)
    met, sentence = gate(summarise(few))
    assert not met and "20 scored" in sentence and "Not met." in sentence
    assert not gate(summarise(scores.assign(edge_3=-scores["edge_3"])))[0]  # enough calls, wrong sign

    page = scorecard_markdown(few, 25, "NIFTYBEES", at("2026-12-20 10:00"))
    assert "25 calls are in the journal" in page and "| All calls | 3 | 20 |" in page
    assert "## Latest scored calls" in page

    empty = scorecard_markdown(score_calls(read_calls_empty(), lambda s: FLAT, FLAT), 0, "NIFTYBEES", at("2026-12-20 10:00"))
    assert "| All calls | 1 | 0 |  |  |  |" in empty and "Not met." in empty


def read_calls_empty():
    return journal([])


def test_scorecard_says_how_many_calls_are_too_new_to_count():
    # Candles end on Thursday 10 Dec. Calls logged that evening enter on Friday, which has no candle yet.
    thursday = candles([100], [100], index=SESSIONS[:1])
    calls = journal([
        ("2026-12-10 08:30", "ACME", "up", 1.0, "order_win", "a1", "news"),     # enters at Thursday's open
        ("2026-12-10 23:35", "ACME", "up", 1.0, "order_win", "a2", "news"),
        ("2026-12-10 23:35", "CASK", "down", -1.0, "legal", "c1", "news"),
    ])
    assert calls_ahead(calls, thursday) == 2
    assert calls_ahead(calls, FLAT) == 0 and calls_ahead(read_calls_empty(), FLAT) == 0
    assert calls_ahead(calls, thursday.iloc[:0]) == 3

    scores = score_calls(calls, lambda s: thursday, thursday)
    assert list(scores["symbol"]) == ["ACME"]
    page = scorecard_markdown(scores, len(calls), "NIFTYBEES", at("2026-12-10 23:47"),
                              ahead=calls_ahead(calls, thursday))
    assert ("3 calls are in the journal. 2 of them are for a session that has no NIFTYBEES candle yet, so they "
            "are not scored or counted below. The other 1 make 1 stock-and-session calls after netting") in page
    plain = scorecard_markdown(scores, 1, "NIFTYBEES", at("2026-12-10 23:47"))
    assert "1 calls are in the journal. They make 1 stock-and-session calls" in plain


# ---- the commands -----------------------------------------------------


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A working folder with stored candles, a stand-in instrument list and no network."""
    from accurate_trader import cli
    from accurate_trader.models import Instrument

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AT_DATA_DIR", str(tmp_path / "data"))
    instruments = [Instrument(s, f"NSE_EQ|{s}", "NSE_EQ", name) for s, name in SYMBOLS.items()]
    instruments.append(Instrument("NIFTY 50", "NSE_INDEX|Nifty 50", "NSE_INDEX", "Nifty 50"))
    monkeypatch.setattr(cli, "_broker", lambda settings: SimpleNamespace(instruments=lambda: instruments))
    store = CandleStore(tmp_path / "data")
    day = Interval.parse("1d")
    store.write("NIFTYBEES", day, candles([200, 200, 201, 202, 203, 204, 205], [200, 202, 202, 204, 204, 204, 206]))
    store.write("ACME", day, candles([90, 100, 103, 104, 106, 108, 111], [99, 102, 104, 105, 107, 110, 112]))
    store.write("CASK", day, candles([50, 50, 50, 50, 50, 50, 50], [50, 49, 48, 47, 46, 45, 44]))
    return tmp_path


def test_news_commands_from_feeds_to_scorecard(workspace, monkeypatch, capsys):
    from accurate_trader import cli
    captured = {}

    def fake_run(folder, scorer, symbols, **kwargs):
        captured.update(symbols=symbols, model=scorer.model, kwargs=kwargs)
        return run(folder, ScriptedScorer(SCRIPT), symbols, now=clock("2026-12-10 21:00"),
                   sources=(NSE, PAPER), fetch=feeds((NSE, NSE_FEED), (PAPER, PAPER_FEED)), **kwargs)

    monkeypatch.setattr(cli, "news_run", fake_run)
    monkeypatch.setenv("AT_NEWS_MODEL", "claude-haiku-5-5")

    assert main(["news-score", "--dir", "news"]) == 1
    assert "No calls are logged" in capsys.readouterr().out

    assert main(["news-run", "--dir", "news"]) == 0
    out = capsys.readouterr().out
    assert captured["symbols"] == SYMBOLS  # the index is not a stock the model may name
    assert captured["model"] == "claude-haiku-5-5"
    assert "May rise ACME" in out and "May fall CASK" in out and "places no orders" in out

    assert main(["news-run", "--dir", "news", "--symbols", "ACME", "--model", "claude-opus-5-5", "--dry-run"]) == 0
    assert captured["symbols"] == {"ACME": "Acme Industries Limited"} and captured["model"] == "claude-opus-5-5"
    assert captured["kwargs"]["dry_run"] is True

    assert main(["news-score", "--dir", "news"]) == 0
    out = capsys.readouterr().out
    assert "| All calls | 1 | 2 | 100 |" in out
    scores = pd.read_csv(workspace / "news" / "scorecard.csv").set_index("symbol")
    assert scores.loc["ACME", "edge_5"] == pytest.approx(0.08)
    assert scores.loc["CASK", "edge_1"] == pytest.approx(0.03)  # called down, fell 2% while the benchmark rose 1%
    assert (workspace / "news" / "scorecard.md").exists()


def test_news_run_reports_a_missing_key_without_a_traceback(workspace, monkeypatch, capsys):
    from accurate_trader import cli

    def failing(folder, scorer, symbols, **kwargs):
        raise NewsError("No Anthropic API key found. Put your key in .env as ANTHROPIC_API_KEY.")

    monkeypatch.setattr(cli, "news_run", failing)
    assert main(["news-run", "--dir", "news"]) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err

"""Turn the journal of calls into a ranked list of stocks for the next session."""

from __future__ import annotations

import pandas as pd

from ..models import MARKET_TZ

OPEN_HOUR, OPEN_MINUTE = 9, 15
#: Stocks shown on each side of the list.
TOP_N = 15

WATCHLIST_COLUMNS = [
    "symbol", "direction", "score", "week", "items", "events", "held", "reason", "quote", "title", "url",
]


def last_open(now: pd.Timestamp) -> pd.Timestamp:
    """The most recent weekday 09:15 at or before ``now``.

    Exchange holidays are not known here, so after a holiday the window is the
    holiday's 09:15 and not the last real session's. That only makes the list
    shorter: calls logged before then were already listed on the earlier days.
    """
    now = now.tz_convert(MARKET_TZ)
    day = now.normalize()
    while True:
        opening = day + pd.Timedelta(hours=OPEN_HOUR, minutes=OPEN_MINUTE)
        if day.day_of_week < 5 and opening <= now:
            return opening
        day -= pd.Timedelta(days=1)


def _distinct(calls: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """One row per group: the call with the largest score, the earliest on a tie.

    The same story reaches the journal several times, from a filing and from
    each newspaper that covers it. Counting it once keeps a much-reported
    event from outranking a larger one reported once.
    """
    if calls.empty:
        return calls
    ordered = calls.assign(_size=calls["score"].abs()).sort_values(
        ["_size", "logged_at"], ascending=[False, True], kind="stable"
    )
    return ordered.drop_duplicates(by).drop(columns="_size")


def rank(calls: pd.DataFrame, now: pd.Timestamp, held: set[str] | None = None) -> pd.DataFrame:
    """Stocks with a net call since the last market open, strongest first.

    ``calls`` is the journal (see ``agent.read_calls``). ``score`` is the sum
    of a stock's distinct calls in the window, each worth direction x strength
    x confidence. ``week`` is the same sum over the last seven days, which
    shows news that has been building.
    """
    held = held or set()
    if calls.empty:
        return pd.DataFrame(columns=WATCHLIST_COLUMNS)
    recent = calls[calls["logged_at"] > last_open(now)]
    week = calls[calls["logged_at"] > now - pd.Timedelta(days=7)]
    week = _distinct(week.assign(_day=week["logged_at"].dt.date), ["symbol", "event", "direction", "_day"])
    week_score = week.groupby("symbol")["score"].sum()

    rows = []
    distinct = _distinct(recent, ["symbol", "event", "direction"])
    for symbol, group in distinct.groupby("symbol"):
        score = float(group["score"].sum())
        if abs(score) < 1e-9:
            continue  # calls in both directions that cancel out
        direction = "up" if score > 0 else "down"
        same_way = group[group["direction"] == direction]
        top = same_way.iloc[0]
        rows.append(
            {
                "symbol": symbol,
                "direction": direction,
                "score": round(score, 2),
                "week": round(float(week_score.get(symbol, 0.0)), 2),
                "items": int(recent.loc[recent["symbol"] == symbol, "item_id"].nunique()),
                "events": ", ".join(dict.fromkeys(same_way["event"])),
                "held": symbol in held,
                "reason": top["reason"],
                "quote": top["quote"],
                "title": top["title"],
                "url": top["url"],
            }
        )
    table = pd.DataFrame(rows, columns=WATCHLIST_COLUMNS)
    if table.empty:
        return table
    return table.assign(_size=table["score"].abs()).sort_values(
        ["_size", "symbol"], ascending=[False, True], kind="stable"
    ).drop(columns="_size").reset_index(drop=True)


def _cell(text: object) -> str:
    return str(text).replace("|", "/").replace("\n", " ").strip()


def _section(table: pd.DataFrame, names: dict[str, str], total: int) -> list[str]:
    """One direction's table. ``total`` is how many stocks the run found, which can exceed the rows shown."""
    if table.empty:
        return ["None.", ""]
    lines = ["| # | Stock | Score | 7 days | Items | Event | Why |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for place, row in enumerate(table.itertuples(index=False), start=1):
        name = names.get(row.symbol, "")
        stock = f"**{row.symbol}**" + (f" {_cell(name)}" if name else "")
        if row.held:
            stock += " (held in the paper account)"
        lines.append(
            f"| {place} | {stock} | {row.score:+.1f} | {row.week:+.1f} | {row.items} | "
            f"{_cell(row.events).replace('_', ' ')} | {_cell(row.reason)} |"
        )
    lines.append("")
    if total > len(table):
        lines += [f"These are the {len(table)} strongest of {total}. The other {total - len(table)} "
                  f"{'is' if total - len(table) == 1 else 'are'} in watchlist.csv.", ""]
    return lines


def _evidence(table: pd.DataFrame) -> list[str]:
    lines = []
    for row in table.itertuples(index=False):
        source = f"[{_cell(row.title)}]({row.url})" if row.url else _cell(row.title)
        lines.append(f"- **{row.symbol}** ({row.score:+.1f}): \"{_cell(row.quote)}\" from {source}")
    return lines


def watchlist_markdown(table: pd.DataFrame, now: pd.Timestamp, names: dict[str, str], notes: list[str],
                       top_n: int = TOP_N) -> str:
    """The watchlist page. ``notes`` are the lines about this run and the scorecard."""
    all_up = table[table["direction"] == "up"]
    all_down = table[table["direction"] == "down"]
    up, down = all_up.head(top_n), all_down.head(top_n)
    held_down = table[(table["direction"] == "down") & table["held"]]
    lines = [
        "# News watchlist",
        "",
        f"Written {now.strftime('%Y-%m-%d %H:%M')} India time, for the next trading session. "
        f"It covers calls logged since the market last opened ({last_open(now).strftime('%a %d %b %H:%M')}).",
        "",
        "This list is information only. It places no orders and changes no strategy. A model read "
        "headlines and filing subjects, not the full articles or documents, and its calls are unproven "
        "until the scorecard says otherwise.",
        "",
    ]
    if not held_down.empty:
        lines += ["**Held in the paper account and called down:** " + ", ".join(held_down["symbol"]) + ".", ""]
    lines += [f"## May rise ({len(all_up)})", ""] + _section(up, names, len(all_up))
    lines += [f"## May fall ({len(all_down)})", "",
              "Delivery shares cannot be sold short, so these are stocks to avoid or to review if held.", ""]
    lines += _section(down, names, len(all_down))
    shown = pd.concat([up, down])
    if not shown.empty:
        lines += ["## Evidence", "",
                  "The words each call rests on, checked to be in the item, and the strongest item for each stock.", ""]
        lines += _evidence(shown) + [""]
    lines += ["## How to read it", "",
              "- **Score** adds up a stock's calls since the last open. One call is worth its strength (1 to 3) "
              "times the model's confidence (0.4, 0.7 or 1.0), negative when the call is down. The same event "
              "reported by several sources counts once.",
              "- **7 days** is the same sum over the last week, so a stock with news building has a larger "
              "number there.",
              "- **Items** is how many separate filings or articles produced a call on the stock.", ""]
    lines += ["## This run", ""] + [f"- {note}" for note in notes] + [""]
    return "\n".join(lines)

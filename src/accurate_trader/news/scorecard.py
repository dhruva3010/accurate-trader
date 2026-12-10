"""Score every logged call against what the stock then did.

A call is scored as if the stock were bought at the open of the first session
that opened after the call was logged, and sold at the close 1, 3 or 5
sessions on (the close of that same session for 1). The stock's return is
compared with the benchmark's over the same span. Because the entry is
always after the call was written down, a call can never be credited with a
move that had already happened.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .watchlist import OPEN_HOUR, OPEN_MINUTE, _distinct

HORIZONS = (1, 3, 5)
#: The horizon the gate is judged on.
GATE_HORIZON = 3
#: Scored calls needed before the watchlist may be considered as a filter.
GATE_CALLS = 200
GATE_T = 2.0

SCORE_COLUMNS = (
    ["entry_date", "symbol", "direction", "score", "kind", "logged_at"]
    + [f"{name}_{n}" for n in HORIZONS for name in ("ret", "bench", "edge")]
)


def entry_position(logged_at: pd.Timestamp, sessions: pd.DatetimeIndex) -> int | None:
    """Position in ``sessions`` of the first session that opened after ``logged_at``."""
    opens = sessions + pd.Timedelta(hours=OPEN_HOUR, minutes=OPEN_MINUTE)
    position = int(opens.searchsorted(logged_at, side="right"))
    return position if position < len(sessions) else None


def calls_ahead(calls: pd.DataFrame, benchmark: pd.DataFrame) -> int:
    """How many journal calls have a first session that has no candle yet, so they are not in the scores."""
    if calls.empty:
        return 0
    if benchmark.empty:
        return len(calls)
    return int(calls["logged_at"].map(lambda t: entry_position(t, benchmark.index) is None).sum())


def score_calls(calls: pd.DataFrame, read: Callable[[str], pd.DataFrame], benchmark: pd.DataFrame) -> pd.DataFrame:
    """One row per stock and entry session, with its returns where the candles exist yet.

    Calls on one stock for one entry session are netted the way the watchlist
    nets them, so the scorecard measures what the watchlist showed.
    """
    if calls.empty or benchmark.empty:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    sessions = benchmark.index
    positions = calls["logged_at"].map(lambda t: entry_position(t, sessions))
    placed = calls[positions.notna()].assign(_pos=positions.dropna().astype(int))
    rows = []
    frames: dict[str, pd.DataFrame] = {}
    for (symbol, position), group in placed.groupby(["symbol", "_pos"]):
        distinct = _distinct(group, ["event", "direction"])
        net = float(distinct["score"].sum())
        if abs(net) < 1e-9:
            continue
        direction = "up" if net > 0 else "down"
        top = distinct[distinct["direction"] == direction].iloc[0]
        if symbol not in frames:
            frames[symbol] = read(symbol)
        stock = frames[symbol]
        entry = sessions[position]
        row = {"entry_date": entry.date().isoformat(), "symbol": symbol, "direction": direction,
               "score": round(net, 2), "kind": top["kind"], "logged_at": group["logged_at"].min()}
        for n in HORIZONS:
            ret = bench = edge = np.nan
            if position + n - 1 < len(sessions):
                leave = sessions[position + n - 1]
                if entry in stock.index and leave in stock.index:
                    ret = float(stock.at[leave, "close"] / stock.at[entry, "open"] - 1.0)
                    bench = float(benchmark.at[leave, "close"] / benchmark.at[entry, "open"] - 1.0)
                    edge = (ret - bench) * (1.0 if direction == "up" else -1.0)
            row[f"ret_{n}"], row[f"bench_{n}"], row[f"edge_{n}"] = ret, bench, edge
        rows.append(row)
    table = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    return table.sort_values(["entry_date", "symbol"], kind="stable").reset_index(drop=True)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Count, share right, average edge and t-statistic by group and horizon."""
    groups = {
        "All calls": scores,
        "Called up": scores[scores["direction"] == "up"],
        "Called down": scores[scores["direction"] == "down"],
        "From filings": scores[scores["kind"] == "filing"],
        "From news": scores[scores["kind"] == "news"],
    }
    rows = []
    for label, group in groups.items():
        for n in HORIZONS:
            edge = group[f"edge_{n}"].dropna()
            count = len(edge)
            spread = float(edge.std(ddof=1)) if count > 1 else np.nan
            rows.append({
                "group": label,
                "sessions": n,
                "scored": count,
                "right_pct": 100.0 * float((edge > 0).mean()) if count else np.nan,
                "edge_pct": 100.0 * float(edge.mean()) if count else np.nan,
                "t": float(edge.mean() / (spread / np.sqrt(count))) if count > 1 and spread > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def gate(summary: pd.DataFrame) -> tuple[bool, str]:
    """Whether the calls have earned a say in other strategies, and a sentence on why."""
    row = summary[(summary["group"] == "All calls") & (summary["sessions"] == GATE_HORIZON)].iloc[0]
    need = (f"at least {GATE_CALLS} calls scored at {GATE_HORIZON} sessions, with a positive average edge "
            f"and a t-statistic above {GATE_T:g}")
    have = f"{int(row['scored'])} scored"
    if row["scored"] > 1 and not np.isnan(row["t"]):
        have += f", average edge {row['edge_pct']:+.2f}%, t {row['t']:.1f}"
    met = bool(row["scored"] >= GATE_CALLS and row["edge_pct"] > 0 and row["t"] > GATE_T)
    return met, f"The gate needs {need}. Now: {have}. {'Met.' if met else 'Not met.'}"


def _number(value: float, layout: str) -> str:
    return "" if value is None or np.isnan(value) else format(value, layout)


def scorecard_markdown(scores: pd.DataFrame, logged: int, benchmark_name: str, now: pd.Timestamp,
                       ahead: int = 0) -> str:
    """The scorecard page. ``ahead`` is the count from ``calls_ahead``: calls too new to be in ``scores``."""
    summary = summarise(scores)
    met, sentence = gate(summary)
    waiting = int(scores[f"edge_{HORIZONS[0]}"].isna().sum()) if not scores.empty else 0
    counted = (f"{ahead} of them are for a session that has no {benchmark_name} candle yet, so they are not "
               f"scored or counted below. The other {logged - ahead} make" if ahead else "They make")
    lines = [
        "# News scorecard",
        "",
        f"Written {now.strftime('%Y-%m-%d %H:%M')} India time. {logged} calls are in the journal. "
        f"{counted} {len(scores)} stock-and-session calls after netting, of which {waiting} have no "
        "candle yet for their first session.",
        "",
        "Each call is scored as if the stock were bought at the open of the first session after the call "
        "was logged and sold at the close 1, 3 or 5 sessions on. Edge is the stock's return minus "
        f"{benchmark_name}'s over the same span, in the direction of the call. It is before trading costs, "
        "which are about 0.3% for a delivery round trip.",
        "",
        "| Calls | Sessions held | Scored | Right % | Average edge % | t |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.group} | {row.sessions} | {row.scored} | {_number(row.right_pct, '.0f')} | "
                     f"{_number(row.edge_pct, '+.2f')} | {_number(row.t, '.1f')} |")
    lines += ["", "## Gate", "",
              "The watchlist stays information only until its calls show an edge. " + sentence,
              "", "Passing the gate would make the watchlist a candidate filter for other strategies. "
              "It would still place no orders.", ""]
    done = scores.dropna(subset=[f"edge_{HORIZONS[0]}"]).tail(25)
    if not done.empty:
        lines += ["## Latest scored calls", "",
                  "| Entry | Stock | Call | Score | " + " | ".join(f"Edge {n}s %" for n in HORIZONS) + " |",
                  "| --- | --- | --- | --- | " + " | ".join("---" for _ in HORIZONS) + " |"]
        for row in done.iloc[::-1].itertuples(index=False):
            edges = " | ".join(_number(100.0 * getattr(row, f"edge_{n}"), "+.2f") for n in HORIZONS)
            lines.append(f"| {row.entry_date} | {row.symbol} | {row.direction} | {row.score:+.1f} | {edges} |")
        lines.append("")
    return "\n".join(lines)

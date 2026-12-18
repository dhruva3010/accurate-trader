"""Command line entry point: ``at <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .backtest import EngineConfig, MarketData, format_metrics, run_backtest
from .brokers.base import BrokerError
from .brokers.upstox import UpstoxBroker
from .config import Settings
from .costs import CostModel, Product, SlippageModel
from .data import CandleStore, big_falls, clean_daily, download_candles
from .evaluate import evaluate, to_markdown
from .models import MARKET_TZ, Interval
from .news import ClaudeScorer, NewsError, run as news_run, score_calls, scorecard_markdown
from .news.agent import held_symbols, read_calls
from .news.scorecard import calls_ahead
from .paper import Account, step as paper_step
from .strategies import REGISTRY


def _today() -> date:
    """Today's date in India, whatever time zone this computer is set to."""
    return pd.Timestamp.now(tz=MARKET_TZ).date()


def _symbols(args: argparse.Namespace) -> list[str]:
    symbols: list[str] = []
    if args.symbols:
        symbols += [s.strip() for s in args.symbols.split(",")]
    if args.symbols_file:
        for line in Path(args.symbols_file).read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#")[0].strip()
            if line:
                symbols.append(line.split(",")[0].strip())
    symbols = [s.upper() for s in symbols if s]
    if not symbols:
        raise SystemExit("Give --symbols RELIANCE,TCS or --symbols-file path/to/list.txt")
    return list(dict.fromkeys(symbols))


def _value(text: str):
    """Turn a command-line value into a number, a true/false, nothing, or leave it as text."""
    lowered = text.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("none", "null", ""):
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text.strip()


def _params(pairs: list[str] | None) -> dict:
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--param needs key=value, got {pair!r}")
        out[key.strip()] = _value(value)
    return out


def _read(store: CandleStore, symbol: str, interval: Interval, args: argparse.Namespace):
    """Stored candles for one symbol and the cleaning notes for it.

    Daily candles are cleaned over their whole history first, then cut to the
    requested dates, so the result does not depend on the dates asked for.
    """
    if interval.unit != "days" or getattr(args, "raw", False):
        return store.read(symbol, interval, args.start, args.end), []
    frame, notes = clean_daily(symbol, store.read(symbol, interval))
    if args.start is not None:
        frame = frame[frame.index >= pd.Timestamp(args.start, tz=MARKET_TZ)]
    if args.end is not None:
        frame = frame[frame.index < pd.Timestamp(args.end, tz=MARKET_TZ) + pd.Timedelta(days=1)]
    return frame, notes


def _load_frames(
    args: argparse.Namespace, store: CandleStore, interval: Interval
) -> tuple[dict, list[str]]:
    """Candles for every requested symbol, and one line per symbol that cleaning changed."""
    frames, missing, notes = {}, [], []
    for symbol in _symbols(args):
        frame, changes = _read(store, symbol, interval, args)
        notes += [f"{symbol}: {change}" for change in changes]
        if frame.empty:
            missing.append(symbol)
        else:
            frames[symbol] = frame
    if missing:
        shown = ", ".join(missing[:20]) + (f" and {len(missing) - 20} more" if len(missing) > 20 else "")
        print(f"No usable {interval} candles for: {shown}. Run `at download` first.")
    if notes:
        print(f"Cleaning changed {len({n.split(':')[0] for n in notes})} symbols. "
              "Run `at check-data` to see each change.")
    return frames, notes


def _strategy(args: argparse.Namespace):
    try:
        return REGISTRY[args.strategy](**_params(args.param))
    except TypeError as exc:
        raise SystemExit(f"Bad --param for {args.strategy}: {exc}")


def _broker(settings: Settings) -> UpstoxBroker:
    return UpstoxBroker(settings.upstox_access_token, cache_dir=settings.data_dir / "instruments")


def cmd_download(args: argparse.Namespace, settings: Settings) -> int:
    store = CandleStore(settings.data_dir)
    result = download_candles(
        _broker(settings),
        store,
        _symbols(args),
        Interval.parse(args.interval),
        args.start,
        args.end,
        progress=lambda symbol, message: print(f"{symbol:<14}{message}"),
    )
    print(f"\n{len(result.saved)} symbols saved, {len(result.failed)} failed.")
    return 1 if result.failed else 0


def cmd_instruments(args: argparse.Namespace, settings: Settings) -> int:
    needle = args.search.upper()
    matches = [
        i for i in _broker(settings).instruments()
        if needle in i.symbol.upper() or needle in i.name.upper()
    ]
    for inst in matches[:50]:
        print(f"{inst.symbol:<16}{inst.segment:<12}{inst.key:<28}{inst.name}")
    print(f"\n{len(matches)} matches" + (" (first 50 shown)" if len(matches) > 50 else ""))
    return 0


def cmd_costs(args: argparse.Namespace, settings: Settings) -> int:
    model = CostModel()
    for product, label in ((Product.INTRADAY, "Intraday"), (Product.DELIVERY, "Delivery")):
        c = model.round_trip(args.value, product)
        print(
            f"{label} round trip on ₹{args.value:,.0f}: ₹{c.total:,.2f} "
            f"({100 * c.total / args.value:.3f}%)  "
            f"[brokerage {c.brokerage:.2f}, STT {c.stt:.2f}, exchange {c.exchange:.2f}, "
            f"SEBI {c.sebi:.2f}, stamp {c.stamp_duty:.2f}, DP {c.dp:.2f}, GST {c.gst:.2f}]"
        )
    return 0


def cmd_backtest(args: argparse.Namespace, settings: Settings) -> int:
    frames, _ = _load_frames(args, CandleStore(settings.data_dir), Interval.parse(args.interval))
    if not frames:
        return 1

    config = EngineConfig(
        capital=args.capital or settings.capital,
        slippage=SlippageModel(bps=args.slippage_bps),
        intraday_leverage=args.leverage,
    )
    result = run_backtest(MarketData(frames), _strategy(args), config)
    metrics = result.metrics()
    print(format_metrics(metrics))

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        result.trades.to_csv(out / "trades.csv", index=False)
        result.fills.to_csv(out / "fills.csv", index=False)
        result.rejections.to_csv(out / "rejections.csv", index=False)
        result.equity.to_csv(out / "equity.csv")
        (out / "metrics.json").write_text(
            json.dumps(metrics, indent=2, default=float), encoding="utf-8"
        )
        print(f"\nSaved trades, fills, equity and metrics to {out}/")
    return 0


def cmd_evaluate(args: argparse.Namespace, settings: Settings) -> int:
    interval = Interval.parse(args.interval)
    store = CandleStore(settings.data_dir)
    frames, notes = _load_frames(args, store, interval)
    if not frames:
        return 1

    benchmark = None
    if args.benchmark:
        benchmark, _ = _read(store, args.benchmark.upper(), interval, args)
        if benchmark.empty:
            print(f"No stored {interval} candles for the benchmark {args.benchmark}.")
            return 1

    vary = {}
    for item in args.vary or []:
        key, _, values = item.partition("=")
        vary[key.strip()] = [_value(v) for v in values.split(",") if v.strip()]

    _strategy(args)  # fail early on a bad --param
    config = EngineConfig(
        capital=args.capital or settings.capital,
        slippage=SlippageModel(bps=args.slippage_bps),
        intraday_leverage=args.leverage,
    )
    try:
        ev = evaluate(
            REGISTRY[args.strategy],
            frames,
            args.split,
            params=_params(args.param),
            config=config,
            stress_bps=args.stress_bps,
            benchmark=benchmark,
            benchmark_label=f"Buy and hold {args.benchmark.upper()}" if args.benchmark else "",
            vary=vary,
            data_notes=notes,
        )
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    report = to_markdown(ev)
    print(report)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(report, encoding="utf-8")
        (out / "evaluation.json").write_text(
            json.dumps(
                {"verdict": ev.verdict, "reasons": ev.reasons, "rows": ev.rows,
                 "benchmark": ev.benchmark, "sensitivity": ev.sensitivity},
                indent=2, default=float,
            ),
            encoding="utf-8",
        )
        print(f"Saved report.md and evaluation.json to {out}/")
    return 0


def cmd_check_data(args: argparse.Namespace, settings: Settings) -> int:
    """Show what cleaning changes in stored daily candles, and the falls it leaves alone."""
    store = CandleStore(settings.data_dir)
    interval = Interval.parse("1d")
    symbols = _symbols(args) if (args.symbols or args.symbols_file) else store.symbols(interval)
    changed = falls = 0
    for symbol in symbols:
        frame, notes = clean_daily(symbol, store.read(symbol, interval))
        for note in notes:
            print(f"{symbol:<14}{note}")
        changed += bool(notes)
        for day, before, after in big_falls(frame):
            falls += 1
            print(f"{symbol:<14}UNEXPLAINED fall on {day}: {before:.2f} to {after:.2f} "
                  f"({100 * (after / before - 1):.0f}%)")
    print(f"\n{len(symbols)} symbols checked. Cleaning changes {changed}. "
          f"{falls} one-day falls beyond 40% are left as they are: each is either a real "
          "crash or a demerger that is not in the list yet.")
    return 0


#: Daily history loaded before a paper account's opening date. Every indicator
#: in the shortlisted strategies needs less than two years.
PAPER_HISTORY = timedelta(days=3 * 366)
DAY, MINUTE = Interval.parse("1d"), Interval.parse("1m")


def cmd_paper_start(args: argparse.Namespace, settings: Settings) -> int:
    folder = Path(args.dir)
    account = Account(
        name=args.name or folder.name,
        strategy=args.strategy,
        params=_params(args.param),
        symbols=_symbols(args),
        capital=args.capital or settings.capital,
        slippage_bps=args.slippage_bps,
        trade_from=args.opening,
        benchmark=args.benchmark.upper() if args.benchmark else None,
        created_at=pd.Timestamp.now(tz=MARKET_TZ).isoformat(timespec="seconds"),
    )
    try:
        REGISTRY[account.strategy](**account.params)
    except TypeError as exc:
        raise SystemExit(f"Bad --param for {account.strategy}: {exc}")
    try:
        account.save(folder)
    except FileExistsError as exc:
        raise SystemExit(str(exc))
    print(f"Opened paper account {account.name!r} in {folder}/ with {len(account.symbols)} symbols, "
          f"₹{account.capital:,.0f}, from {account.trade_from}. No order is sent to any broker.\n"
          f"Run `at paper-step --dir {folder} --update all` to bring it up to date.")
    return 0


def cmd_paper_step(args: argparse.Namespace, settings: Settings) -> int:
    folder = Path(args.dir)
    try:
        account = Account.load(folder)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))
    store = CandleStore(settings.data_dir)
    history_from = account.trade_from - PAPER_HISTORY
    extra = [account.benchmark] if account.benchmark else []
    progress = (lambda symbol, message: print(f"{symbol:<14}{message}")) if args.verbose else None

    broker = _broker(settings) if args.update else None
    if args.update:
        watch = folder / "watch.txt"
        symbols = account.symbols
        if args.update == "watch" and watch.exists():
            symbols = watch.read_text(encoding="utf-8").split()
        # Ask only for what is new: from each symbol's last stored day. Asking from
        # the start of the history window would repeat a request for every stock
        # that listed inside it, on every run.
        starts: dict[date, list[str]] = {}
        for symbol in dict.fromkeys(symbols + extra):
            stored = store.coverage(symbol, DAY)
            starts.setdefault(stored[1] if stored else history_from, []).append(symbol)
        saved, failed, readjusted = 0, {}, []
        for start, group in sorted(starts.items()):
            result = download_candles(broker, store, group, DAY, start, _today(), progress=progress)
            saved += len(result.saved)
            readjusted.extend(result.readjusted)
            failed.update(result.failed)
        print(f"Daily candles: {saved} symbols updated, {len(failed)} failed, "
              f"{len(readjusted)} had their history replaced after a split or bonus.")
        if readjusted:
            more = f" and {len(readjusted) - 10} more" if len(readjusted) > 10 else ""
            print(f"  History replaced: {', '.join(sorted(readjusted)[:10])}{more}")
        for symbol, reason in list(failed.items())[:10]:
            print(f"  {symbol}: {reason}")

    def read(symbol: str) -> pd.DataFrame:
        frame, _ = clean_daily(symbol, store.read(symbol, DAY))
        return frame[frame.index >= pd.Timestamp(history_from, tz=MARKET_TZ)]

    frames = {s: f for s in account.symbols if not (f := read(s)).empty}
    if not frames:
        print("No daily candles stored for this account's symbols. Run with `--update all`.")
        return 1
    benchmark = read(account.benchmark) if account.benchmark else None

    def minutes(symbol: str, day: date) -> pd.DataFrame:
        return store.read(symbol, MINUTE, day, day)

    result = paper_step(folder, frames, benchmark=benchmark, minute_reader=minutes)
    todo = result.unmeasured_fills
    if args.update and not todo.empty:
        # 1-minute candles for a fill day let its slippage be measured.
        for day, group in todo.groupby("date"):
            when = date.fromisoformat(day)
            download_candles(broker, store, sorted(set(group["symbol"])), MINUTE,
                             when, when, progress=progress)
        result = paper_step(folder, frames, benchmark=benchmark, minute_reader=minutes)

    print(result.status)
    print(f"Files are in {folder}/ (status.md, next-orders.csv, positions.csv, fills.csv, "
          "equity.csv, and orders.csv, the journal).")
    return 0


def _news_symbols(args: argparse.Namespace, settings: Settings) -> dict[str, str]:
    """NSE symbols the model may name, with company names, from the Upstox instrument list."""
    names = {i.symbol.upper(): i.name for i in _broker(settings).instruments() if i.segment == "NSE_EQ"}
    if args.symbols or args.symbols_file:
        wanted = set(_symbols(args))
        names = {symbol: name for symbol, name in names.items() if symbol in wanted}
    if not names:
        raise SystemExit("No NSE symbols to watch. Check --symbols-file.")
    return names


def cmd_news_run(args: argparse.Namespace, settings: Settings) -> int:
    folder = Path(args.dir)
    try:
        held = held_symbols(Path(args.paper_dir) if args.paper_dir else None)
        result = news_run(
            folder,
            ClaudeScorer(model=args.model or settings.news_model),
            _news_symbols(args, settings),
            held=held,
            max_age_hours=args.max_age_hours,
            max_items=args.max_items,
            dry_run=args.dry_run,
        )
    except NewsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        for item in result.new_items:
            when = item.published.strftime("%d %b %H:%M") if item.published is not None else "no time"
            print(f"{when}  {item.source:<28}{item.title[:90]}")
            if item.kind == "filing":
                print(f"{'':<42}{item.summary[:150]}")
        print()
    for note in result.notes:
        print(note)
    up = result.watchlist[result.watchlist["direction"] == "up"]
    down = result.watchlist[result.watchlist["direction"] == "down"]
    print(f"\nWatchlist since the last market open: {len(up)} stocks may rise, {len(down)} may fall.")
    for label, table in (("May rise", up), ("May fall", down)):
        for row in table.head(10).itertuples(index=False):
            print(f"  {label:<9}{row.symbol:<14}{row.score:+5.1f}  {row.reason[:100]}")
    print(f"\nThe full list is in {folder}/watchlist.md. It is information only and places no orders.")
    return 0


def cmd_news_score(args: argparse.Namespace, settings: Settings) -> int:
    folder = Path(args.dir)
    calls = read_calls(folder)
    if calls.empty:
        print(f"No calls are logged in {folder}/ yet. Run `at news-run --dir {folder}` first.")
        return 1
    store = CandleStore(settings.data_dir)
    benchmark = args.benchmark.upper()
    symbols = sorted(set(calls["symbol"]))
    if args.update:
        broker = _broker(settings)
        first = calls["logged_at"].min().date() - timedelta(days=7)
        starts: dict[date, list[str]] = {}
        for symbol in symbols + [benchmark]:
            stored = store.coverage(symbol, DAY)
            starts.setdefault(stored[1] if stored and stored[0] <= first else first, []).append(symbol)
        saved, failed = 0, {}
        for start, group in sorted(starts.items()):
            result = download_candles(broker, store, group, DAY, start, _today())
            saved += len(result.saved)
            failed.update(result.failed)
        print(f"Daily candles: {saved} symbols updated, {len(failed)} failed.")
        for symbol, reason in list(failed.items())[:10]:
            print(f"  {symbol}: {reason}")

    def read(symbol: str) -> pd.DataFrame:
        frame, _ = clean_daily(symbol, store.read(symbol, DAY))
        return frame

    bench = read(benchmark)
    if bench.empty:
        print(f"No daily candles stored for {benchmark}. Run with `--update`.")
        return 1
    scores = score_calls(calls, read, bench)
    now = pd.Timestamp.now(tz=MARKET_TZ)
    page = scorecard_markdown(scores, len(calls), benchmark, now, ahead=calls_ahead(calls, bench))
    (folder / "scorecard.md").write_text(page, encoding="utf-8")
    scores.to_csv(folder / "scorecard.csv", index=False)
    print(page)
    print(f"Files are in {folder}/ (scorecard.md and scorecard.csv).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="at", description="Accurate Trader")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_symbols(p: argparse.ArgumentParser) -> None:
        p.add_argument("--symbols", help="comma-separated trading symbols, e.g. RELIANCE,TCS")
        p.add_argument("--symbols-file", help="text file with one symbol per line")

    def add_range(p: argparse.ArgumentParser, required: bool) -> None:
        p.add_argument("--interval", default="1d", help="candle size: 1m, 5m, 15m, 1h, 1d (default 1d)")
        p.add_argument("--start", type=date.fromisoformat, required=required, help="YYYY-MM-DD")
        p.add_argument(
            "--end", type=date.fromisoformat, default=_today() if required else None,
            help="YYYY-MM-DD (default: today for downloads, all stored data for backtests)",
        )

    p = sub.add_parser("download", help="download candles from Upstox into the local store")
    add_symbols(p)
    add_range(p, required=True)
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("instruments", help="search the Upstox instrument list")
    p.add_argument("search", help="part of a symbol or company name")
    p.set_defaults(func=cmd_instruments)

    p = sub.add_parser("costs", help="show round-trip charges for a position size")
    p.add_argument("--value", type=float, default=100_000, help="position value in rupees")
    p.set_defaults(func=cmd_costs)

    def add_run(p: argparse.ArgumentParser) -> None:
        p.add_argument("--strategy", choices=sorted(REGISTRY), required=True)
        add_symbols(p)
        add_range(p, required=False)
        p.add_argument("--param", action="append", metavar="KEY=VALUE",
                       help="override a strategy setting, e.g. --param top_n=10 (repeatable)")
        p.add_argument("--capital", type=float, help="starting capital in rupees (default from .env)")
        p.add_argument("--slippage-bps", type=float, default=5.0, help="slippage per side in basis points")
        p.add_argument("--leverage", type=float, default=1.0,
                       help="intraday exposure allowed per rupee of equity (default 1, no leverage)")
        p.add_argument("--raw", action="store_true",
                       help="use daily candles exactly as stored, without cleaning")

    p = sub.add_parser("check-data", help="show what cleaning changes in stored daily candles")
    add_symbols(p)
    p.set_defaults(func=cmd_check_data)

    p = sub.add_parser("backtest", help="run a strategy on stored candles")
    add_run(p)
    p.add_argument("--out", help="folder to save trades, fills, equity and metrics")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser(
        "evaluate", help="judge a strategy on held-out data at normal and stressed slippage"
    )
    add_run(p)
    p.add_argument("--split", type=date.fromisoformat, required=True,
                   help="first out-of-sample date, YYYY-MM-DD")
    p.add_argument("--stress-bps", type=float, default=10.0, help="stressed slippage per side")
    p.add_argument("--benchmark", help="stored symbol to compare with, e.g. NIFTYBEES")
    p.add_argument("--vary", action="append", metavar="KEY=V1,V2",
                   help="also test these values of one setting (repeatable)")
    p.add_argument("--out", help="folder to save report.md and evaluation.json")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("paper-start", help="open a paper account (no real orders, ever)")
    p.add_argument("--dir", required=True, help="folder for the account, e.g. paper/momentum")
    p.add_argument("--name", help="name shown in reports (default: the folder name)")
    p.add_argument("--strategy", choices=sorted(REGISTRY), required=True)
    add_symbols(p)
    p.add_argument("--param", action="append", metavar="KEY=VALUE",
                   help="strategy setting, fixed for the life of the account (repeatable)")
    p.add_argument("--capital", type=float, help="starting capital in rupees (default from .env)")
    p.add_argument("--slippage-bps", type=float, default=5.0, help="assumed slippage per side")
    p.add_argument("--from", dest="opening", type=date.fromisoformat, default=_today(),
                   help="first day the account exists, YYYY-MM-DD (default: today)")
    p.add_argument("--benchmark", help="symbol to compare with, e.g. NIFTYBEES")
    p.set_defaults(func=cmd_paper_start)

    p = sub.add_parser("paper-step", help="bring a paper account up to date and show its orders")
    p.add_argument("--dir", required=True, help="the account's folder")
    p.add_argument("--update", choices=["watch", "all"],
                   help="download daily candles first: for the most traded symbols and the "
                        "holdings (watch), or for every symbol of the account (all)")
    p.add_argument("--verbose", action="store_true", help="print one line per downloaded symbol")
    p.set_defaults(func=cmd_paper_step)

    p = sub.add_parser("news-run", help="read the news feeds and write a watchlist (no orders, ever)")
    p.add_argument("--dir", required=True, help="folder for the agent's files, e.g. news")
    add_symbols(p)
    p.add_argument("--paper-dir", help="a paper account's folder, to mark the stocks it holds")
    p.add_argument("--model", help="Claude model to use (default from .env, else claude-opus-5-5)")
    p.add_argument("--max-age-hours", type=float, default=72.0,
                   help="ignore items older than this (default 72, which covers a weekend)")
    p.add_argument("--max-items", type=int, default=600, help="most items sent to the model in one run (default 600)")
    p.add_argument("--dry-run", action="store_true",
                   help="read and screen the feeds, list what is new, and stop before the model")
    p.set_defaults(func=cmd_news_run)

    p = sub.add_parser("news-score", help="score the logged news calls against what the stocks did")
    p.add_argument("--dir", required=True, help="the news agent's folder")
    p.add_argument("--update", action="store_true", help="download daily candles for the called stocks first")
    p.add_argument("--benchmark", default="NIFTYBEES", help="symbol to compare with (default NIFTYBEES)")
    p.set_defaults(func=cmd_news_score)
    return parser


def _use_utf8_output() -> None:
    """Print as UTF-8 everywhere.

    Windows gives a redirected or piped program its legacy code page, which
    has no rupee sign, so printing a report there would fail.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _use_utf8_output()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    pd.set_option("display.width", 160)
    args = build_parser().parse_args(argv)
    try:
        return args.func(args, Settings.load())
    except BrokerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

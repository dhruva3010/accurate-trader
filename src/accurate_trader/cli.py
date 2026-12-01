"""Command line entry point: ``at <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from .backtest import EngineConfig, MarketData, format_metrics, run_backtest
from .brokers.base import BrokerError
from .brokers.upstox import UpstoxBroker
from .config import Settings
from .costs import CostModel, Product, SlippageModel
from .data import CandleStore, download_candles
from .models import Interval
from .strategies import REGISTRY


def _symbols(args: argparse.Namespace) -> list[str]:
    symbols: list[str] = []
    if args.symbols:
        symbols += [s.strip() for s in args.symbols.split(",")]
    if args.symbols_file:
        for line in Path(args.symbols_file).read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                symbols.append(line.split(",")[0].strip())
    symbols = [s.upper() for s in symbols if s]
    if not symbols:
        raise SystemExit("Give --symbols RELIANCE,TCS or --symbols-file path/to/list.txt")
    return list(dict.fromkeys(symbols))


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
    interval = Interval.parse(args.interval)
    store = CandleStore(settings.data_dir)
    frames, missing = {}, []
    for symbol in _symbols(args):
        frame = store.read(symbol, interval, args.start, args.end)
        if frame.empty:
            missing.append(symbol)
        else:
            frames[symbol] = frame
    if missing:
        print(f"No stored {interval} candles for: {', '.join(missing)}. Run `at download` first.")
    if not frames:
        return 1

    config = EngineConfig(
        capital=args.capital or settings.capital,
        slippage=SlippageModel(bps=args.slippage_bps),
    )
    result = run_backtest(MarketData(frames), REGISTRY[args.strategy](), config)
    metrics = result.metrics()
    print(format_metrics(metrics))

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        result.trades.to_csv(out / "trades.csv", index=False)
        result.fills.to_csv(out / "fills.csv", index=False)
        result.rejections.to_csv(out / "rejections.csv", index=False)
        result.equity.to_csv(out / "equity.csv")
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
        print(f"\nSaved trades, fills, equity and metrics to {out}/")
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
            "--end", type=date.fromisoformat, default=date.today() if required else None,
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

    p = sub.add_parser("backtest", help="run a strategy on stored candles")
    p.add_argument("--strategy", choices=sorted(REGISTRY), required=True)
    add_symbols(p)
    add_range(p, required=False)
    p.add_argument("--capital", type=float, help="starting capital in rupees (default from .env)")
    p.add_argument("--slippage-bps", type=float, default=5.0, help="slippage per side in basis points")
    p.add_argument("--out", help="folder to save trades, fills, equity and metrics")
    p.set_defaults(func=cmd_backtest)
    return parser


def main(argv: list[str] | None = None) -> int:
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

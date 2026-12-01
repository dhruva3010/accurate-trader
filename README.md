# Accurate Trader

Backtesting and paper trading bot for NSE cash equities and index ETFs.

Release 1 covers backtesting and paper trading only. It places no live orders.

## Status

| Step | What | State |
| --- | --- | --- |
| 1 | Strategy research and shortlist | Done |
| 2 | Data layer and backtest engine | Done (this code) |
| 3 | Shortlisted strategies and backtest report | Next |
| 4 | Paper trading on the live Upstox feed | Later |
| 5 | News agent | Later |

## Setup

Python 3.11 or newer is required.

```bash
git clone https://github.com/dhruva3010/accurate-trader
cd accurate-trader
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env             # then put your Upstox token in .env
pytest                           # every test should pass
```

Your Upstox token goes in `.env` as `UPSTOX_ACCESS_TOKEN`. That file is ignored by git. Never commit it or paste the token anywhere else.

## Commands

```bash
# Find an instrument
at instruments RELIANCE

# Download candles into ./data (only missing dates are fetched on later runs)
at download --symbols RELIANCE,TCS,NIFTYBEES --interval 1d --start 2015-01-01
at download --symbols RELIANCE,TCS --interval 1m --start 2022-01-01

# See what a round trip costs for a position size
at costs --value 100000

# Run a backtest on stored candles and save the trades
at backtest --strategy sma-cross --symbols RELIANCE,TCS --interval 1d --out runs/demo
```

`sma-cross` is a demonstration strategy that exists to exercise the engine. It is not one of the shortlisted strategies and nothing suggests it is profitable.

## Data limits

Upstox serves daily candles from January 2000 and minute candles from January 2022. Requests are split automatically to respect its per-request limits (one month for 1 to 15 minute candles, one quarter for longer intraday candles, under a decade for daily) and its rate limits.

## How the backtester stays honest

- A strategy is called after each bar closes and can read only bars up to that one.
- An order placed on one bar can first fill on the next bar. Market orders fill at that bar's open. Stop and limit orders fill when a later bar trades through their price, or at the open if the bar gaps past it.
- When one bar touches both a stop loss and a profit target, the stop is assumed to come first. When an entry fills inside a bar that also touches its stop loss, the trade is counted as stopped out.
- Every fill pays Upstox's published charges (brokerage, STT, exchange charge, SEBI fee, stamp duty, DP charge, GST) and slippage of 5 basis points per side by default. See `src/accurate_trader/costs.py`.
- Intraday positions are closed at 15:15. Delivery positions cannot be sold short.
- `find_lookahead` runs a strategy on full and on truncated data and reports any order that differs, which catches strategies that read the future.
- Results with fewer than 100 trades are marked inconclusive.

## Writing a strategy

```python
from accurate_trader.backtest import Context
from accurate_trader.costs import Product
from accurate_trader.strategies import Strategy


class BuyDips(Strategy):
    name = "buy-dips"

    def on_bar(self, ctx: Context) -> None:
        for symbol in ctx.symbols:
            closes = ctx.history(symbol, 20).close          # closed bars only
            if len(closes) == 20 and closes[-1] < closes.mean() * 0.95:
                if ctx.position(symbol, Product.DELIVERY) == 0:
                    ctx.buy(symbol, 10, Product.DELIVERY, stop_loss=closes[-1] * 0.95)
```

Add the class to `REGISTRY` in `src/accurate_trader/strategies/__init__.py` to run it from the command line.

## Layout

```
src/accurate_trader/
  brokers/      broker interface and the Upstox adapter (Groww and others plug in here)
  data/         local Parquet candle store and incremental download
  backtest/     engine, metrics and the lookahead check
  strategies/   strategy interface and strategies
  costs.py      charges and slippage
  cli.py        the `at` command
tests/          run with `pytest`
```

## Known gaps

- The Upstox adapter is tested against the documented response format with recorded-style responses. It has not yet been run against the live API.
- Candles are used as Upstox returns them. Whether they are adjusted for splits and bonuses still has to be confirmed.
- ETF charges differ slightly from stock charges and are not modelled separately yet.

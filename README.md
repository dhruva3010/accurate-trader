# Accurate Trader

Backtesting and paper trading bot for NSE cash equities and index ETFs.

Release 1 covers backtesting and paper trading only. It places no live orders.

## Status

| Step | What | State |
| --- | --- | --- |
| 1 | Strategy research and shortlist | Done |
| 2 | Data layer and backtest engine | Done |
| 3 | Shortlisted strategies and the evaluation command | Code done. Not yet run on real data |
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

## Strategies

| Name | Type | Candles | Rule in one line |
| --- | --- | --- | --- |
| `orb` | Intraday | 1m | Trade the breakout of the first 5 minutes, only in the stocks with the highest opening relative volume |
| `vwap-trend` | Intraday | 5m | Long above the session VWAP, short below, flat overnight |
| `momentum` | Delivery | 1d | Hold the top stocks by volatility-adjusted 6 and 12 month return, rebalanced monthly |
| `rsi2` | Delivery | 1d | Buy a sharp dip in an uptrend, sell when it recovers above its 5-day average |
| `index-trend` | Delivery | 1d | Hold an index ETF while the index is above its 200-day average |
| `sma-cross` | Delivery | 1d | Demonstration only. It exercises the engine and is not a shortlisted strategy |

Each strategy file under `src/accurate_trader/strategies/` states its rules and the paper they come from. Settings can be changed with `--param`, for example `--param top_n=10`.

## Judging a strategy

`at evaluate` runs a strategy over all the data at normal and at stressed slippage, then splits the result at a date. The part before the date is in sample and may be used for tuning. The part from the date on is out of sample and decides the verdict.

```bash
at evaluate --strategy momentum --symbols-file universes/nifty200.txt --interval 1d \
    --split 2019-01-01 --benchmark NIFTYBEES --vary top_n=10,20,30 --out runs/momentum

at evaluate --strategy orb --symbols-file universes/nifty100.txt --interval 1m \
    --split 2025-01-01 --vary top_n=3,5,10 --out runs/orb
```

- **PASS** means it made money out of sample at stressed slippage, after all costs.
- **FAIL** means it lost money there.
- **INCONCLUSIVE** means it made fewer than 100 trades out of sample.

A pass means the strategy survived this test. It does not mean it will make money.

Symbol list files are plain text with one trading symbol per line. They are not included yet, so create `universes/nifty100.txt` and similar from the current index constituents.

## Data limits

Upstox serves daily candles from January 2000 and minute candles from January 2022. Requests are split automatically to respect its per-request limits (one month for 1 to 15 minute candles, one quarter for longer intraday candles, under a decade for daily) and its rate limits.

## How the backtester stays honest

- A strategy is called after each bar closes and can read only bars up to that one.
- An order placed on one bar can first fill on the next bar. Market orders fill at that bar's open. Stop and limit orders fill when a later bar trades through their price, or at the open if the bar gaps past it.
- When one bar touches both a stop loss and a profit target, the stop is assumed to come first. When an entry fills inside a bar that also touches its stop loss, the trade is counted as stopped out.
- Every fill pays Upstox's published charges (brokerage, STT, exchange charge, SEBI fee, stamp duty, DP charge, GST) and slippage of 5 basis points per side by default. See `src/accurate_trader/costs.py`.
- Intraday positions are closed at 15:15. Delivery positions cannot be sold short.
- Exits at a bar's open are processed before entries, so a sale can fund a purchase on the same bar.
- `find_lookahead` runs a strategy on full and on truncated data and reports any order that differs, which catches strategies that read the future. All five strategies pass it in the tests.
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
  strategies/   strategy interface, indicators and the strategies
  evaluate.py   in-sample and out-of-sample evaluation and its report
  costs.py      charges and slippage
  cli.py        the `at` command
tests/          run with `pytest`
```

## Known gaps

- The Upstox adapter is tested against the documented response format with recorded-style responses. It has not yet been run against the live API.
- Candles are used as Upstox returns them. Whether they are adjusted for splits and bonuses still has to be confirmed.
- ETF charges differ slightly from stock charges and are not modelled separately yet.
- No strategy has been run on real market data yet, so there are no real results. The tests use synthetic prices that only prove each rule behaves as written.
- Index symbol lists are not included. Lists built from today's constituents leave out dropped and delisted stocks, which flatters past results.
- The intraday strategies assume intraday short selling is allowed for every symbol, which is not true of every stock on every day.

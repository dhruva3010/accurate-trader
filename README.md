# Accurate Trader

Backtesting and paper trading bot for NSE cash equities and index ETFs.

Release 1 covers backtesting and paper trading only. It places no live orders.

## Status

| Step | What | State |
| --- | --- | --- |
| 1 | Strategy research and shortlist | Done |
| 2 | Data layer and backtest engine | Done |
| 3 | Shortlisted strategies and the evaluation command | Code done. Daily strategies run once on real data (see First results). Intraday strategies not run yet |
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

# See what cleaning changes in the stored daily candles, and the big falls it leaves alone
at check-data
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

To test on a stock list that could have been known at the time, give the strategy every stock you have candles for and let it pick the most traded ones date by date:

```bash
at evaluate --strategy momentum --symbols-file universes/all.txt --interval 1d \
    --split 2019-01-01 --benchmark NIFTYBEES --param universe_size=200 --out runs/momentum
```

`momentum` and `rsi2` accept `universe_size`. On each date it keeps the N stocks with the highest traded value over the previous six months.

- **PASS** means it made money out of sample at stressed slippage, after all costs.
- **FAIL** means it lost money there, or lost more than half its capital before the split, which leaves little to trade with afterwards.
- **INCONCLUSIVE** means it made fewer than 100 trades out of sample.

A pass means the strategy survived this test. It does not mean it will make money.

Symbol list files are plain text with one trading symbol per line. `universes/nifty100.txt` and `universes/nifty200.txt` hold the index members on 2 December 2026, taken from NSE's official files. They are today's members, not the members on each past date, which matters a great deal (see First results).

## First results on real data

Run on 2 December 2026 with daily candles from 2005, split at 2019-01-01, starting capital ₹5,00,000. The out-of-sample figures are at stressed slippage, after all costs.

| Strategy | Symbols | Verdict | Out of sample | Buy and hold NIFTYBEES | What it means |
| --- | --- | --- | --- | --- | --- |
| `momentum` | NIFTY 200 | PASS | +1039%, drawdown 38% | +160%, drawdown 36% | Not trustworthy yet. See below |
| `rsi2` | NIFTY 100 | FAIL | -40%, drawdown 43% | +160%, drawdown 36% | About 0.1% profit per trade before stress, so slippage decides the result |
| `index-trend` | NIFTYBEES, BANKBEES | INCONCLUSIVE | +46%, drawdown 13% | +152%, drawdown 42% (both ETFs) | Only 12 trades. It cut the drawdown and gave up most of the return |

The momentum number is inflated by the symbol list. The list is today's NIFTY 200, so it already contains the stocks that went on to multiply. The 47 symbols whose data starts in 2017 or later produced about 45% of the out-of-sample profit. The result needs a symbol list built only from what was known on each date before it means anything.

## Data limits

Upstox serves daily candles from January 2000 and minute candles from January 2022. On 2 December 2026 the instrument file and the candle history both answered without an access token. Requests are split automatically to respect its per-request limits (one month for 1 to 15 minute candles, one quarter for longer intraday candles, under a decade for daily) and its rate limits.

## How the backtester stays honest

- A strategy is called after each bar closes and can read only bars up to that one.
- An order placed on one bar can first fill on the next bar. Market orders fill at that bar's open. Stop and limit orders fill when a later bar trades through their price, or at the open if the bar gaps past it.
- When one bar touches both a stop loss and a profit target, the stop is assumed to come first. When an entry fills inside a bar that also touches its stop loss, the trade is counted as stopped out.
- Every fill pays Upstox's published charges (brokerage, STT, exchange charge, SEBI fee, stamp duty, DP charge, GST) and slippage of 5 basis points per side by default. See `src/accurate_trader/costs.py`.
- Intraday positions are closed at 15:15, or at 15:10 from 3 August to 4 December 2026, when normal trading in F&O stocks ended at 15:15. Delivery positions cannot be sold short.
- Daily candles are cleaned when they are loaded (the stored files are not changed): rows with a zero price are dropped, and history before a long gap, an impossible one-day rise or coarsely rounded prices is dropped as if the stock had listed later. Five confirmed demergers are adjusted out, using the close of the ex-date. A one-day fall is never removed, because real crashes happen. `--raw` turns cleaning off.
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

Found when the Upstox adapter was first run against the live API on 2 December 2026:

- Splits and bonuses are adjusted in Upstox candles. Demergers are not. Five were seen in the NIFTY 200 history (ADANIENT 2015, CGPOWER 2016, SIEMENS 2025, TMPV 2025, VEDL 2026) and are now adjusted when candles are loaded. Demergers in other stocks are not, and each counts as a loss the holder did not really suffer. `at check-data` lists every one-day fall beyond 40% so they can be checked.
- Some history is wrong: rows dated before a stock was listed (360ONE, SBICARD, MAZDOCK), prices of zero (VEDL in 2005, MAZDOCK in 2018), and old prices rounded so hard after adjustment that returns are meaningless (BAJFINANCE before mid-2010). Cleaning drops these, using rules that have only been checked against the NIFTY 200.
- Daily candles are not always stamped at midnight by Upstox. The adapter now moves them to midnight and keeps one row per day. Daily files downloaded before that fix must be deleted and downloaded again.
- From 3 August to 4 December 2026 normal trading in F&O stocks ended at 15:15 and a closing auction followed, so minute bars from 15:15 on have no volume in that period. The backtester squares off at 15:10 on those days. From 7 December 2026 normal trading runs to 15:30 again. The dates come from news coverage of the SEBI circulars, not from the circulars themselves.
- The latest day's candles can arrive late. Download the morning after.

Still open from before:

- The symbol lists under `universes/` are today's index members, which flatters past results. `universe_size` avoids that by ranking stocks by traded value on each date, but it has not been run on real data yet, and stocks that have since been delisted are missing from Upstox either way.
- ETF charges differ slightly from stock charges and are not modelled separately yet.
- The intraday strategies assume intraday short selling is allowed for every symbol, which is not true of every stock on every day.
- The intraday strategies (`orb`, `vwap-trend`) have not been run on real data.

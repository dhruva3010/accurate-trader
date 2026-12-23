# Accurate Trader

Backtesting and paper trading bot for NSE cash equities and index ETFs, with a news agent that writes a daily watchlist.

Release 1 covers backtesting, paper trading and the news watchlist only. It places no live orders.

## Status

| Step | What | State |
| --- | --- | --- |
| 1 | Strategy research and shortlist | Done |
| 2 | Data layer and backtest engine | Done |
| 3 | Shortlisted strategies and the evaluation command | Done. All five strategies run on real data (see Results on real data) |
| 4 | Paper trading | Command done (see Paper trading). A paper account for `momentum` is the next thing to run |
| 5 | News agent | Commands done (see News agent). Its calls are unproven until the scorecard has scored about 200 of them |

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

Your Upstox token goes in `.env` as `UPSTOX_ACCESS_TOKEN`, and your Anthropic API key for the news agent as `ANTHROPIC_API_KEY`. That file is ignored by git. Never commit it or paste either value anywhere else.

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

# Open a paper account, then bring it up to date after each market close
at paper-start --dir paper/momentum --strategy momentum --symbols-file universes/all.txt \
    --param universe_size=200 --param enter_on_start=true --benchmark NIFTYBEES
at paper-step --dir paper/momentum --update watch

# Read the news feeds and write a watchlist, then score earlier calls against prices
at news-run --dir news --paper-dir paper/momentum
at news-score --dir news --update
```

## Strategies

| Name | Type | Candles | Rule in one line | After testing |
| --- | --- | --- | --- | --- |
| `momentum` | Delivery | 1d | Hold the top stocks by volatility-adjusted 6 and 12 month return, rebalanced monthly | Passed. Paper traded |
| `index-trend` | Delivery | 1d | Hold an index ETF while the index is above its 200-day average | Inconclusive. Not traded |
| `rsi2` | Delivery | 1d | Buy a sharp dip in an uptrend, sell when it recovers above its 5-day average | Failed. Dropped |
| `vwap-trend` | Intraday | 5m | Long above the session VWAP, short below, flat overnight | Failed. Dropped |
| `orb` | Intraday | 1m | Trade the breakout of the first 5 minutes, only in the stocks with the highest opening relative volume | Failed. Dropped |
| `sma-cross` | Delivery | 1d | Demonstration only. It exercises the engine and is not a shortlisted strategy | Not tested |

The dropped strategies stay in the code so that their results can be reproduced. They are not paper traded.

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

Symbol list files are plain text with one trading symbol per line. `universes/nifty100.txt` and `universes/nifty200.txt` hold the index members on 2 December 2026, taken from NSE's official files. They are today's members, not the members on each past date, which matters a great deal (see Results on real data).

## Results on real data

Run on 2 December 2026 with starting capital ₹5,00,000. Daily strategies use candles from 2005 and are split at 2019-01-01. Intraday strategies use candles from 2022 and are split at 2025-01-01. Returns are after all costs at stressed slippage, and the out-of-sample part decides the verdict.

| Strategy | Symbols | Verdict | Result | What it means |
| --- | --- | --- | --- | --- |
| `momentum` | The 200 most traded NSE stocks on each date | PASS | +508% out of sample (25.6% a year), drawdown 35% | Beat NIFTYBEES (+160%, drawdown 36%) and the same 200 stocks held in equal weight (+202% before costs). Its worst fall before 2019 was 72%, and it lost 18% in 2025 |
| `rsi2` | The 100 most traded NSE stocks on each date | FAIL | -75% out of sample | Over 21 years the trades made ₹18.66 lakh before charges and paid ₹18.71 lakh in charges |
| `index-trend` | NIFTYBEES, BANKBEES | INCONCLUSIVE | +46% out of sample, drawdown 13% | Only 12 trades. Buy and hold made +152% with a drawdown of 42% |
| `vwap-trend` | 2 ETFs, and 6 large stocks | FAIL | Lost over 99% before the split | With no charges and no slippage it made +17% over 10,744 trades. Costs take all of it many times over |
| `orb` | Today's NIFTY 100 | FAIL | -75% out of sample, after losing 90% before the split | 45% of trades are stopped in the minute they enter, where a 1-minute candle cannot show which price came first. On the kindest reading of those fills it still loses 70% over five years after costs |

Three things changed the momentum number, and each made it smaller and more believable:

- **The stock list.** On today's NIFTY 200 the same rules show +1107%, because that list already contains the stocks that went on to multiply. The honest run starts from 2,426 NSE stocks and on each date keeps the 200 with the highest traded value over the previous six months (`universe_size=200`).
- **The data.** Cleaning changes 339 of 2,429 symbols. `at check-data` lists each change, and the 98 one-day falls beyond 40% that it leaves alone. Many of those are demergers not yet in the adjustment list.
- **Delisted stocks are still missing.** Upstox serves only stocks listed today, so a company that went to zero is not in the test. This flatters every result here by an unknown amount.

Ten trades made 63% of the momentum profit out of sample, so a real account that misses a few of them would do much worse. Nearby settings give similar results (`top_n` 10, 20, 30: +557%, +526%, +457% at normal slippage).

## Paper trading

A paper account runs a strategy forward on real candles and never sends an order. There is no order-placing code in this project.

```bash
at paper-start --dir paper/momentum --strategy momentum --symbols-file universes/all.txt \
    --param universe_size=200 --param enter_on_start=true --benchmark NIFTYBEES
at paper-step --dir paper/momentum --update all      # first run, and once a week (quickest at a weekend)
at paper-step --dir paper/momentum --update watch    # every trading day after 16:00 IST
```

`paper-start` fixes the rules: strategy, settings, symbols, capital and opening date. They cannot be changed afterwards. `enter_on_start=true` makes `momentum` buy its first portfolio on the opening day instead of waiting for the next month to begin.

`paper-step` downloads new daily candles, replays the account with the same engine the backtests use, and writes these files into the account's folder:

| File | What it holds |
| --- | --- |
| `status.md` | Account value, holdings, the orders for the next session's open, and the checks below |
| `next-orders.csv` | The orders for the next session's open |
| `orders.csv` | The journal: every order, with the time it was first published. Never rewritten |
| `state.json` | The last day the journal covers. Orders for days up to it come from the journal alone |
| `fills.csv` | Each fill, whether its order was published before that session opened, and measured slippage |
| `positions.csv`, `equity.csv` | Holdings and the account value day by day |
| `watch.txt` | The 400 most traded symbols and the holdings, which `--update watch` keeps fresh |

What keeps it honest:

- **Orders are published before they fill.** A fill counts as on time only if its order was in the journal before that session opened at 09:15. The rest are reported as late.
- **The past cannot be rewritten.** For every day the journal already covers, the account places the journal's orders and nothing else. Upstox adjusts a stock's whole price history after a split or bonus and revises some closing prices overnight, so the same rules run on today's candles can pick different orders for an old day. Those differences are listed under Notes in `status.md` and change nothing. Shares bought before a split are scaled, so 9 shares before a 20-for-1 split are held as 180. `state.json` holds the last day the journal covers.
- **Half-published days are not used.** Upstox publishes a day's candles symbol by symbol. A day is used only when nearly all watched symbols have it. After 16:00 IST the day's candle is read from Upstox's current-session path, so orders for tomorrow can be published this evening.
- **Splits and bonuses do not look like crashes.** When Upstox rewrites a stock's past prices, the daily update notices that a stored close has changed and downloads that stock's history again.
- **Slippage is measured.** Fills are assumed at the opening price plus slippage. For each fill, the 1-minute candles of that day show what actually traded in the first minute and the first five minutes.

What it does not do: it does not read a live order book, so the measured slippage is from candles, and it does not model an order too large for the opening trades. For a ₹5 lakh account in the 200 most traded stocks both are small.

## News agent

The news agent reads exchange filings and business news, asks Claude which stocks each item is likely to move over the next one to five sessions, and writes a ranked watchlist. It never places an order, and nothing else in the project reads its output yet.

```bash
at news-run --dir news --dry-run                    # read the feeds and list what is new, without the model
at news-run --dir news --paper-dir paper/momentum   # score the new items and write news/watchlist.md
at news-score --dir news --update                   # score earlier calls against prices, into news/scorecard.md
```

`news-run` needs an Anthropic API key in `.env` as `ANTHROPIC_API_KEY` (see https://platform.claude.com/docs/en/get-api-key). The model is `claude-opus-5-5` unless `AT_NEWS_MODEL` in `.env` or `--model` names another Claude model. If the model declines a batch on policy grounds, Anthropic retries it on that model's standard fallback within the same request.

Run it in the evening at about 21:00 India time, once more shortly before midnight, and again before the open at about 08:30. Each run sends only items no earlier run has sent, so it can be run as often as you like.

NSE's feed holds only the current day's filings and is emptied at midnight India time (checked on 11 December 2026: at 00:20 it held one filing). A filing that no run has read by midnight is never read, so the run shortly before midnight is the one that catches results published late in the evening, and the morning run sees only what was filed after midnight. Each run that has at least one new item pays a fixed cost for the list of NSE stocks in the prompt, about 73,000 tokens written to the cache.

What it reads (checked on 10 December 2026):

| Source | Kind | What the feed gives |
| --- | --- | --- |
| NSE corporate announcements | Filings | Company, subject and one line of text. About 1,200 a day |
| Economic Times markets and stocks | News | Headline and summary |
| Business Standard markets and companies | News | Headline and summary |
| Mint markets and companies | News | Headline and summary |

To change the list, put a `sources.json` in the agent's folder: a list of `{"name": ..., "url": ..., "kind": "filing" or "news"}`. Left out on purpose: BSE's announcement feed, which repeats NSE's filings for companies listed on both, inside about 10,000 mutual fund notices a day. Moneycontrol, whose RSS feeds have not been updated since 2024. Reuters, which publishes no public feed. Social media and tip channels.

Files in the agent's folder:

| File | What it holds |
| --- | --- |
| `watchlist.md`, `watchlist.csv` | Stocks that may rise and may fall, ranked, each with its reason, the quoted words and a link. Rewritten every run |
| `calls.csv` | The journal: every call, with the time it was written. Appended to, never rewritten |
| `scorecard.md`, `scorecard.csv` | Each call's result after 1, 3 and 5 sessions against NIFTYBEES, and whether the gate is met |
| `items.jsonl` | Every item sent to the model, so none is sent twice |
| `runs.csv` | One line per run, with the number of items and the model's token use |

What keeps it honest:

- **Calls are written down before they can be scored.** A call is scored from the open of the first session after it was logged, so it gets no credit for a move that had already happened.
- **Every call quotes its evidence.** The program checks that the quoted words are in the item and that the symbol is a real NSE symbol. A call that fails either check is dropped and counted in the run's notes.
- **The same story counts once.** A filing and three articles about one event give one call's worth of score, not four.
- **Routine filings never reach the model.** Fund NAVs, trading-window notices, meeting schedules and the like are left out by subject, and so are filings that give only their subject line. The run's notes say how many.
- **A gate before any use.** The watchlist stays information only until at least 200 calls are scored at three sessions with a positive average edge and a t-statistic above 2. Passing would make it a candidate filter for other strategies. That threshold is this project's own choice, not a published standard.

Limits:

- **It cannot be backtested.** A language model already knows how old news turned out, so the only fair test is forward, and that takes weeks.
- **It reads headlines, not documents.** Many filings say only "has informed the Exchange about Credit Rating", with the detail in an attached PDF that the agent does not open.
- **The effect in the research is small and short.** One day of news predicted about one to two days of returns in the studies behind the design, and less in India.
- **Calls down are warnings, not trades.** Delivery shares cannot be sold short. `--paper-dir` marks the stocks a paper account holds, so a call down on one of them stands out.
- **The watchlist does not know exchange holidays.** On the morning after one it lists only calls logged since the holiday's 09:15. The scorecard is not affected, because it takes sessions from the candles. The edge it reports is before trading costs.
- **Feeds change.** A feed that fails is named in the run's notes and the others still run.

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
  news/         news feeds, the model's calls, the watchlist and the scorecard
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

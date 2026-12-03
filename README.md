# Backtest Everything

Starter code from the [Backtest Everything](https://www.youtube.com/@BacktestEverything) YouTube channel. Real backtests, real data, no fluff.

## Videos with Code

### Tutorial #1 — Your First Backtest
**Video:** [How to Backtest ANY Trading Strategy in Python](https://youtu.be/GH6OCMLfUJI)

A 50/200-day moving average crossover (golden cross / death cross) on 5 years of SPY, compared with buy & hold. Then swap in your own averages, or a whole new strategy, by changing one function.

```
first-backtest/
├── backtest.py          # data -> indicator -> signal -> returns
├── test_backtest.py     # Tests on made-up prices (no internet needed)
└── requirements.txt     # pandas, yfinance
```

**Quick start:**
```bash
cd first-backtest
pip install -r requirements.txt
python backtest.py
```

It prints the 50/200 crossover, the 10/30, 20/50 and 5/20 versions from the video's challenge, and RSI-2 as an example of a different strategy. To test your own idea, write a function that returns 1 on days you want to be in the market and 0 otherwise, then call `backtest(data, your_function)`.

Small differences from the code typed in the video:
- **Returns are compounded** (`cumprod`) instead of added up. Adding daily returns is a shortcut that gets less accurate the longer the test runs.
- **Win rate is per trade**, not per day. A strategy can be up on most days and still lose on most trades.
- **Newer yfinance** returns two header rows; `get_data()` handles that.
- The 200-day average needs 200 days of data, so the crossover sits in cash for most of 2019 while buy & hold is invested.

**Tests:** `python -m pytest test_backtest.py -q` (needs `pytest`).

### Tutorial #2 — 5 Data Sources for Backtesting
**Video:** [5 Free Data Sources for Backtesting](https://youtu.be/U2JHLNY8i5A)

One function per source, so you can pull prices, macro data and options chains the same way.

| Source | Function | Use it for | Cost |
|---|---|---|---|
| yfinance | `get_yfinance("SPY")` | Daily stock/ETF prices | Free, no key |
| Alpha Vantage | `get_alpha_vantage("IBM")` | Stocks, forex, crypto | Free key, 25 calls/day |
| FRED | `get_fred("VIXCLS")` | VIX, rates, inflation, yield curve | Free key |
| DoltHub | `get_dolthub_options(folder, "SPY", start, end)` | End-of-day options chains | Free, install `dolt` |
| ThetaData | `get_thetadata_option_eod(...)` | Intraday and EOD options | Paid, Theta Terminal |

```
data-sources/
├── data_sources.py         # one function per source + VIX filter
├── test_data_sources.py    # Tests with sample responses (no internet, no keys)
└── requirements.txt        # pandas, yfinance, requests, fredapi
```

**Quick start:**
```bash
cd data-sources
pip install -r requirements.txt
python data_sources.py
```

**API keys go in environment variables**, not in the code (and never in a file you commit):
```bash
# Windows PowerShell:  $env:FRED_API_KEY = "your_key"
# Mac/Linux:           export FRED_API_KEY=your_key
```
Use `ALPHAVANTAGE_API_KEY` for Alpha Vantage. With `FRED_API_KEY` set, the demo also tags each SPY day as low, medium or high VIX, using the previous day's close.

**Options data for Tutorial #4:** `get_dolthub_options()` returns the chain with the column names `options_backtest.py` expects. Save it with `df.to_csv("../options-backtesting/data/spy_options_sample.csv", index=False)`. The DoltHub column names live in `DOLT_COLUMNS` at the top of the file, so if the dataset changes, that's the one place to fix. DoltHub has no underlying price column; add one from yfinance (`underlying_price`) so trades held to expiration settle correctly.

**Survivorship bias:** `survivorship_warning(today, members_on_start_date)` lists which of today's tickers weren't in the index when your backtest starts. Those are the stocks that got added because they went up.

Notes: in FRED the VIX series is `VIXCLS`. ThetaData has both a v2 and a newer v3 API; this uses v2, so check their docs if the URL stops working.

**Tests:** `python -m pytest test_data_sources.py -q` (needs `pytest`).

### Tutorial #3 — RSI-2 on 500 Stocks
**Video:** [How I Backtested RSI-2 on 500 Stocks (Full Python Code)](https://youtu.be/JI1LkCam8Ho)

Buy when RSI(2) closes below 10, sell when it closes above 90, long only. Test one stock or scan every S&P 500 stock with free yfinance data. Reports total return vs buy & hold, trades, win rate, profit factor, time in market and max drawdown.

```
rsi2-backtesting/
├── rsi2_backtest.py         # RSI-2 calculation, backtest, S&P 500 scan
├── test_rsi2_backtest.py    # Tests on made-up prices (no internet needed)
└── requirements.txt         # pandas, numpy, yfinance, requests, lxml
```

**Quick start:**
```bash
cd rsi2-backtesting
pip install -r requirements.txt
python rsi2_backtest.py SPY AAPL   # just these tickers
python rsi2_backtest.py            # SPY, then all ~500 S&P stocks (5-10 min)
```

The full scan saves `rsi2_results.csv`. Change `START`, `END`, `BUY_BELOW` and `SELL_ABOVE` at the top of the file, or call `calculate_rsi(close, period=3)` to test RSI-3.

Things to know before you trust the numbers:
- **Next-day trading:** signals use the close, so each trade starts on the next bar. No look-ahead.
- **Survivorship bias:** the scan uses *today's* S&P 500 list from Wikipedia. Stocks that were dropped from the index are missing, which makes the results look better than they were. Use the members as of your start date for a clean test.
- **Costs:** none by default. Pass `cost=0.0005` to `run_rsi_strategy` for 0.05% per entry and exit.
- Your results depend on the dates and the ticker list, so they won't match the video exactly.

**Tests:** `python -m pytest test_rsi2_backtest.py -q` (needs `pytest`).

**"possibly delisted; no price data found" for SPY?** That's almost always yfinance, not the ticker. Run `pip install -U yfinance`. If it still fails with an SSL certificate error, antivirus HTTPS scanning (for example Avast's web shield) is usually blocking it.

### Tutorial #4 — Options Backtesting in Python
**Video:** [How to Backtest Options in Python (Iron Condors, Credit Spreads — Full Code)](https://youtu.be/SoNuHVa7wL4)

Backtest iron condors, credit spreads, and any multi-leg options strategy in Python. Includes strike selection by delta, daily P&L tracking, profit targets, stop losses, and options-specific metrics (win rate, profit factor, expected value, max drawdown).

```
options-backtesting/
├── options_backtest.py         # Iron condor + credit spread backtest
├── test_options_backtest.py    # Tests on a synthetic chain
├── requirements.txt            # pandas, numpy
└── data/
    └── (add your options CSV here)
```

**Quick start:**
```bash
cd options-backtesting
pip install -r requirements.txt
python options_backtest.py
```

**Data:** Save your options chain as `options-backtesting/data/spy_options_sample.csv` (or change the path at the bottom of `options_backtest.py`). Required columns: `date, expiration, strike, option_type, bid, ask, delta` (`option_type` is `put` or `call`; `gamma, theta, vega, iv, open_interest` are optional). You can export this from [DoltHub](https://www.dolthub.com/repositories/post-no-preference/options) (free) or [ThetaData](https://thetadata.net); rename the columns to match if your source uses different names. See [Tutorial #2](https://youtu.be/U2JHLNY8i5A) for the full data setup walkthrough.

**Add an `underlying_price` column** (the stock/ETF close on each date). Trades held to expiration are then settled at their real intrinsic value, so a spread that finishes in the money books its loss. Without it, the script settles at the last quoted price and prints a warning.

**Tests:** `python -m pytest test_options_backtest.py -q` (needs `pytest`) runs the code on a small synthetic chain, including trades that expire in the money.

> **Fix (Nov 2026):** the first version assumed every trade held to expiration expired worthless and kept the full credit, so with no stop loss it could never record a loss. It now settles at intrinsic value. If you downloaded the code before this fix, re-download it and re-run your backtests.

**Key finding from 60+ backtests on the channel:** SPY iron condor, 10 delta, 30 DTE, 50% profit target, no stop loss = **+$18,186 over 5 years, 77% win rate, 1.8 profit factor.** That result comes from the channel's full 5-year SPY dataset; your numbers will depend on the data you load.

### Tutorial #5 — Build a Stock Scanner
**Video:** [How to Build a Stock Scanner in Python (Find Trades Automatically)](https://youtu.be/Qya1Jbuc2Pk)

A backtest looks back over years; a scanner looks at today. This one checks every S&P 500 stock for an RSI(2) buy signal (RSI below 10) and lists them strongest first, with trend, volume, sector and how many days in a row each stock has been oversold.

```
stock-scanner/
├── scanner.py         # RSI-2 scan + MACD, volume spike, golden cross checks
├── test_scanner.py    # Tests on made-up prices (no internet needed)
└── requirements.txt   # pandas, numpy, yfinance, requests, lxml
```

**Quick start:**
```bash
cd stock-scanner
pip install -r requirements.txt
python scanner.py AAPL MSFT NVDA       # just these tickers
python scanner.py                      # the whole S&P 500 (about 5 minutes)
python scanner.py --check golden       # other scans: macd, volume, golden
```

Results print as a table and save to `signals_rsi2_<date>.csv`, so you can track signals over time.

**Columns:** `RSI`, `DaysOversold` (days in a row below 10), `Trend` (`UP` if the price is above its 50-day average), `AvgVolume` (20-day), `Sector`, and `Strength`, a 0-100 score: up to 50 for how low RSI is, up to 30 for days oversold, and 20 for an uptrend.

**Your own scan:** write a function that takes one stock's data and returns a dict (the stock passes) or `None` (it doesn't), then call `scan(tickers, your_check)`. `check_macd_cross`, `check_volume_spike` and `check_golden_cross` are examples.

Small differences from the code in the video:
- It downloads **1 year** of data, not 30 days. RSI-2 only needs a few days, but the 50-day trend needs 50 and the golden cross needs 200.
- MACD and golden cross only fire on the **day of the cross**, not every day the line stays above.
- Run it **after the close or before the open**. During market hours, today's bar is still moving.
- **Email alerts:** `send_alert(results)` uses Python's built-in `smtplib`. Put the settings in environment variables (`SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`, `ALERT_TO`), never in the code. With Gmail, use an app password.

A signal is not a trade. Backtest it first with [Tutorial #3](#tutorial-3--rsi-2-on-500-stocks).

**Tests:** `python -m pytest test_scanner.py -q` (needs `pytest`).

### Tutorial #6 — Filters That Actually Work
**Video:** [Most Trading Filters Make It WORSE — Which Ones Actually Work? (Backtested)](https://youtu.be/Z6i1natV5T4)

Takes the RSI-2 strategy from Tutorial #3 on SPY and tests 20 filters against the unfiltered baseline: VIX level, trend (price above the 200- or 50-day average), volume spikes, and day of week. One table shows trades, win rate, return, profit factor and max drawdown for each, with a verdict.

```
strategy-filters/
├── filters.py         # RSI-2 backtest + VIX, trend, volume, day filters
├── test_filters.py    # Tests on made-up prices (no internet needed)
└── requirements.txt   # pandas, numpy, yfinance, fredapi
```

**Quick start:**
```bash
cd strategy-filters
pip install -r requirements.txt
python filters.py
```

VIX comes from Yahoo Finance (`^VIX`), so no key is needed. If `FRED_API_KEY` is set, it uses FRED's `VIXCLS` instead (see Tutorial #2).

**How the filters work:** a filter only decides whether you may **enter**. Exits are never filtered: once you're in a trade, you sell on the normal RSI-2 exit. (Dropping rows from the data, as `data[data['vix'] <= high]` does in the video, would also delete the exit days and the returns between them.) Each filter is a True/False series, so you can combine them with `&`:

```python
allow = vix_filter(vix, data.index, low=15) & trend_filter(data["Close"], 200)
print(backtest(data, allow))
```

**Verdicts:** a filter with fewer than 20 trades is marked `TOO FEW TRADES`, whatever its numbers. `BETTER` means a higher return *and* a higher profit factor than the baseline. `FEWER, BETTER TRADES` means a higher profit factor but a lower return (the trend filter's typical result).

**Watch out for luck:** test 20 filters and one or two will beat the baseline by chance. So the script runs everything twice: on 2019-2023 (the video's period) and again on 2014-2018, which the results haven't seen. At the end it lists the filters that beat the baseline's profit factor in **both** periods. A filter that only wins in one period was probably luck. For example, "Tue-Thu only" nearly doubles the return in 2019-2023, then does worse than no filter in 2014-2018. Change `RETEST_START` and `RETEST_END` (or the ticker) to re-test on other data.

**The random-day control:** any filter that skips most days can raise the profit factor a lot, because when a dip starts on a skipped day you only get in if RSI is still below 10 on an allowed day, so you tend to buy deeper dips. To separate that from a real effect, the script also runs 100 filters that allow a *random* 1 day in 5. On SPY, the random days score about the same as "Monday only", "Tuesday only" and "Wednesday only" (median profit factor 2.36 vs 1.54 baseline in 2019-2023, 1.68 vs 1.27 in 2014-2018). So the weekday doesn't matter; trading less often does. Use the same control for any filter that throws away most of your signals.

Your numbers depend on the dates and data, so they won't match the video exactly.

**Tests:** `python -m pytest test_filters.py -q` (needs `pytest`).

### Tutorial #7 — MACD on 500 Stocks
**Video:** [I Backtested MACD on 500 Stocks — The Results Will Surprise You](https://youtu.be/iglbEZGQfso)

Backtests the classic MACD crossover (12/26/9): buy when the MACD line crosses above the signal line, sell when it crosses below. It runs on SPY, then on every S&P 500 stock, with RSI-2 from Tutorial #3 run on the same stocks and dates for comparison.

```
macd-backtesting/
├── macd_backtest.py       # MACD, crossovers, backtest, optimizer, 500-stock scan
├── test_macd_backtest.py  # Tests on made-up prices (no internet needed)
└── requirements.txt       # pandas, numpy, yfinance, requests, lxml
```

**Quick start:**
```bash
cd macd-backtesting
pip install -r requirements.txt
python macd_backtest.py              # SPY, optimize on SPY, then the S&P 500
python macd_backtest.py SPY TSLA KO  # just these tickers
```

For each stock you get return, trades, win rate, average win and loss, profit factor and max drawdown, for both MACD and RSI-2. The 500-stock run saves `macd_results.csv` and prints how many stocks each strategy made money on, and the top 5 stocks for each.

**Optimization, done fairly:** the script tests the 64 settings from the video (fast 8/10/12/15, slow 20/26/30/35, signal 5/7/9/12) on SPY **only**, then runs the winner on the other stocks next to 12/26/9. If the SPY winner barely beats the default on stocks it wasn't tuned on, the optimization was curve fitting. In a 2019-2023 run, the SPY winner (8/26/5) returned +66% on SPY against +53% for 12/26/9, but across the other stocks it did slightly *worse* than the default (82% profitable vs 84%).

**Notes:**
- Signals use the close, so each trade starts the next day.
- Crossovers in the first `slow + signal` days are ignored while the averages settle.
- The S&P 500 list is today's, so stocks that were dropped from the index (often the losers) are missing. That flatters the results.

Your numbers depend on the dates and data, so they won't match the video exactly.

**Tests:** `python -m pytest test_macd_backtest.py -q` (needs `pytest`).

### Tutorial #8 — Bollinger Bands on 500 Stocks
**Video:** [I Backtested Bollinger Bands on 500 Stocks — BB vs RSI-2 vs MACD](https://youtu.be/IOjGvrjQ7rs)

Backtests three Bollinger Band strategies (20-day average, 2 standard deviations) on SPY and every S&P 500 stock:

- **Mean reversion:** buy when the close drops below the lower band, sell when it gets back above the middle band.
- **Breakout:** buy when the close breaks above the upper band, sell when it falls below the middle band.
- **Squeeze:** the breakout, but only when the bands were unusually narrow (band width in its bottom 20% of the last 6 months) within the last 5 days.

RSI-2 (Tutorial #3) and MACD 12/26/9 (Tutorial #7) run on the same stocks and dates, so all of them are compared side by side. There's also **RSI-2 with a band-width filter**: it only takes RSI-2 buys when the bands are wider than their 1-year median, using Bollinger Bands as a volatility filter instead of a signal.

```
bollinger-bands/
├── bollinger_backtest.py       # bands, squeeze, 3 BB strategies, RSI-2, MACD, 500-stock scan
├── test_bollinger_backtest.py  # Tests on made-up prices (no internet needed)
└── requirements.txt            # pandas, numpy, yfinance, requests, lxml
```

**Quick start:**
```bash
cd bollinger-bands
pip install -r requirements.txt
python bollinger_backtest.py              # SPY, then the S&P 500
python bollinger_backtest.py SPY TSLA KO  # just these tickers
```

For each stock and strategy you get return, trades, win rate, profit factor and max drawdown. The 500-stock run saves `bollinger_results.csv` and prints, for each strategy, how many stocks it made money on, the average return, the median profit factor and how many stocks had fewer than 20 trades (too few to trust).

**What a 2019-2023 run of this code shows** (495 stocks with data):

| Strategy | Stocks profitable | Average return | Median PF | Stocks with under 20 trades |
|---|---|---|---|---|
| MACD 12/26/9 | 84% | +64.0% | 1.47 | 1% |
| RSI-2 | 81% | +64.6% | 1.33 | 0% |
| BB mean reversion | 69% | +18.8% | 1.46 | 33% |
| RSI-2 + band-width filter | 66% | +20.7% | 1.31 | 1% |
| BB breakout | 63% | +26.9% | 1.18 | 14% |
| BB squeeze | 56% | +11.7% | 1.15 | 100% |

Two results differ from the video. The breakout made money on most stocks here, mostly the high-momentum names (CVNA, TSLA, AMD). The band-width filter *hurt* RSI-2: on SPY it cut the trades from 121 to 47 and the profit factor from 1.54 to 0.86. All three Bollinger strategies still trailed RSI-2 and MACD, and the squeeze never reached 20 trades on any stock.

**Notes:**
- Signals use the close, so each trade starts the next day.
- The squeeze and the filter only compare band width with its own past, so there's no look-ahead. The squeeze needs about 145 days of history before it can fire.
- The S&P 500 list is today's, so stocks that were dropped from the index (often the losers) are missing. That flatters the results.

Your numbers depend on the dates and data, so they won't match the video exactly.

**Tests:** `python -m pytest test_bollinger_backtest.py -q` (needs `pytest`).

### Tutorial #9 — Combine Strategies Into One Portfolio
**Video:** [How to Combine Multiple Strategies Into One Portfolio (Python Backtesting)](https://youtu.be/5vdefzO9wEU)

Puts Tutorials #3, #7 and #8 together. Each S&P 500 stock is classified, given the strategy that suits its type, and then all of them run as one equal-weight portfolio:

| Class | Rule (ADX = 14-day, averaged over 6 months) | Strategy |
|---|---|---|
| Mean reverting | ADX under 25 **and** negative day-to-day return autocorrelation | RSI-2 |
| Trending | ADX over 25 **and** positive autocorrelation | MACD 12/26/9 |
| Neutral | anything else | Bollinger Band mean reversion |

The stocks are classified on **2017-2018** and backtested on **2019-2023**. If you classify on the same years you backtest, the classifier already knows which stocks trended, and the results look better than anything you could have traded. Stocks without two years of history before 2019 are skipped.

```
combine-strategies/
├── combine_strategies.py       # ADX, classifier, 3 strategies, portfolio, comparison
├── test_combine_strategies.py  # Tests on made-up prices (no internet needed)
└── requirements.txt            # pandas, numpy, yfinance, requests, lxml
```

**Quick start:**
```bash
cd combine-strategies
pip install -r requirements.txt
python combine_strategies.py              # the S&P 500
python combine_strategies.py SPY TSLA KO  # classify and test just these
```

The 500-stock run saves `combined_results.csv` (class, ADX, autocorrelation and every strategy's return for each stock) and prints how many stocks landed in each class. It then compares the combined portfolio with running RSI-2, MACD or Bollinger Bands on every stock, and with buy & hold. Each approach gets the share of stocks profitable, average return per stock, portfolio return and portfolio max drawdown.

**What a run of this code shows** (468 stocks: classified on 2017-2018, traded 2019-2023; 162 mean reverting, 90 trending, 216 neutral):

| Approach | Stocks profitable | Avg return per stock | Portfolio return | Portfolio max DD |
|---|---|---|---|---|
| MACD on every stock | 86% | +65.4% | +65.4% | -13.2% |
| RSI-2 on every stock | 81% | +66.1% | +62.6% | -34.5% |
| **Combined (classified)** | 75% | +42.0% | +43.6% | -28.0% |
| BB mean reversion on every stock | 70% | +18.6% | +21.7% | -30.0% |
| Buy & hold | 94% | +125.3% | +139.8% | -38.2% |

When the classification only uses earlier data, the combined portfolio did **not** beat the single strategies. The labels didn't carry forward: RSI-2 actually did better on the stocks labeled "trending" (+79% on average) than on the ones labeled "mean reverting" (+57%). And the largest bucket, neutral, got the weakest strategy (Bollinger Bands). The idea is still worth testing, but a classifier has to prove it predicts *future* behavior before it earns a place in your portfolio.

**Notes:**
- The portfolio is equal weight across all stocks, rebalanced daily. A stock's slot sits in cash while its strategy is out of the market, which is why portfolio returns look smaller than per-stock returns.
- Signals use the close, so each trade starts the next day. A trade still open at the end isn't counted.
- The S&P 500 list is today's, so stocks that were dropped from the index (often the losers) are missing. That flatters the results.

Your numbers depend on the dates and data, so they won't match the video exactly.

**Tests:** `python -m pytest test_combine_strategies.py -q` (needs `pytest`).

---

## Full Tutorial Series

| # | Video | What You Learn |
|---|-------|---------------|
| 1 | [How to Backtest ANY Strategy in Python](https://youtu.be/GH6OCMLfUJI) | Python setup, yfinance, SMA crossover from scratch |
| 2 | [5 Free Data Sources for Backtesting](https://youtu.be/U2JHLNY8i5A) | yfinance, DoltHub, ThetaData, FRED, Tiingo |
| 3 | [RSI-2 on 500 Stocks (Full Code)](https://youtu.be/JI1LkCam8Ho) | Multi-stock backtesting, RSI-2 strategy |
| 4 | [Options Backtesting in Python](https://youtu.be/SoNuHVa7wL4) | Iron condors, credit spreads, delta selection |
| 5 | [Build a Stock Scanner in Python](https://youtu.be/Qya1Jbuc2Pk) | Daily RSI-2 scan of the S&P 500, custom scans |
| 6 | [Filters That Actually Work](https://youtu.be/Z6i1natV5T4) | VIX, trend, volume and day-of-week filters vs a baseline |
| 7 | [MACD on 500 Stocks](https://youtu.be/iglbEZGQfso) | MACD crossover vs RSI-2, fair parameter optimization |
| 8 | [Bollinger Bands on 500 Stocks](https://youtu.be/IOjGvrjQ7rs) | Mean reversion, breakout and squeeze vs RSI-2 and MACD; BB as a filter |
| 9 | [Combine Strategies Into One Portfolio](https://youtu.be/5vdefzO9wEU) | Classify stocks with ADX and autocorrelation, assign strategies, portfolio backtest |

---

## About

I've backtested 60+ options strategies and 150+ stock strategies on the channel. The code in this repo is the same framework behind all of them.

Data doesn't lie.

**Channel:** [youtube.com/@BacktestEverything](https://www.youtube.com/@BacktestEverything)

## License

MIT. See [LICENSE](LICENSE). Educational code, not financial advice: backtest results don't guarantee future returns.

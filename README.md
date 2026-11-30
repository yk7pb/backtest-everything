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

---

## Full Tutorial Series

| # | Video | What You Learn |
|---|-------|---------------|
| 1 | [How to Backtest ANY Strategy in Python](https://youtu.be/GH6OCMLfUJI) | Python setup, yfinance, SMA crossover from scratch |
| 2 | [5 Free Data Sources for Backtesting](https://youtu.be/U2JHLNY8i5A) | yfinance, DoltHub, ThetaData, FRED, Tiingo |
| 3 | [RSI-2 on 500 Stocks (Full Code)](https://youtu.be/JI1LkCam8Ho) | Multi-stock backtesting, RSI-2 strategy |
| 4 | [Options Backtesting in Python](https://youtu.be/SoNuHVa7wL4) | Iron condors, credit spreads, delta selection |

---

## About

I've backtested 60+ options strategies and 150+ stock strategies on the channel. The code in this repo is the same framework behind all of them.

Data doesn't lie.

**Channel:** [youtube.com/@BacktestEverything](https://www.youtube.com/@BacktestEverything)

## License

MIT. See [LICENSE](LICENSE). Educational code, not financial advice: backtest results don't guarantee future returns.

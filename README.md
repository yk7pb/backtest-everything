# Backtest Everything

Starter code from the [Backtest Everything](https://www.youtube.com/@BacktestEverything) YouTube channel. Real backtests, real data, no fluff.

## Videos with Code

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
| 3 | RSI-2 on 500 Stocks (Full Code) | Multi-stock backtesting, RSI-2 strategy |
| 4 | [Options Backtesting in Python](https://youtu.be/SoNuHVa7wL4) | Iron condors, credit spreads, delta selection |

---

## About

I've backtested 60+ options strategies and 150+ stock strategies on the channel. The code in this repo is the same framework behind all of them.

Data doesn't lie.

**Channel:** [youtube.com/@BacktestEverything](https://www.youtube.com/@BacktestEverything)

## License

MIT. See [LICENSE](LICENSE). Educational code, not financial advice: backtest results don't guarantee future returns.

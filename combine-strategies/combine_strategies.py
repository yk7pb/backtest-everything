"""Combine RSI-2, MACD and Bollinger Bands into one portfolio.

From the Backtest Everything tutorial "How to Combine Multiple Strategies
Into One Portfolio" (Tutorial #9).

1. Classify each stock using the 2 years BEFORE the backtest (2017-2018):
     - ADX average under 25 and negative return autocorrelation
           -> mean reverting -> RSI-2
     - ADX average over 25 and positive return autocorrelation
           -> trending       -> MACD 12/26/9
     - anything else         -> neutral        -> Bollinger Band mean reversion
2. Backtest each stock with its assigned strategy (2019-2023).
3. Combine them into one equal-weight portfolio and compare it with
   running a single strategy on every stock, and with buy & hold.

Classifying on earlier data matters: if you classify on the same years you
backtest, the classification already "knows" which stocks trended.

Run:
  python combine_strategies.py              # the S&P 500
  python combine_strategies.py SPY TSLA KO  # just these tickers

Educational code, not financial advice.
"""
import sys
import time
from io import StringIO

import numpy as np
import pandas as pd

CLASSIFY_START = "2017-01-01"
START = "2019-01-01"           # classification ends, backtest starts
END = "2024-01-01"
ADX_PERIOD = 14
ADX_DAYS = 126                 # average ADX over the last ~6 months
ADX_LEVEL = 25

ASSIGN = {"mean_reverting": "rsi2", "trending": "macd",
          "neutral": "bb_mean_rev"}


# ── INDICATORS ───────────────────────────────────────────────────────────────

def calculate_adx(high, low, close, period=ADX_PERIOD):
    """Wilder's ADX: trend strength from 0 to 100, direction ignored."""
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([high - low, (high - close.shift()).abs(),
                    (low - close.shift()).abs()], axis=1).max(axis=1)
    wilder = lambda x: x.ewm(alpha=1 / period, adjust=False).mean()  # noqa
    atr = wilder(tr)
    plus_di = 100 * wilder(plus_dm) / atr
    minus_di = 100 * wilder(minus_dm) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return wilder(dx.fillna(0))


def calculate_rsi(close, period=2):
    """RSI with simple rolling averages (same as Tutorial #3)."""
    delta = close.diff()
    avg_gain = delta.clip(lower=0).rolling(period).mean()
    avg_loss = (-delta).clip(lower=0).rolling(period).mean()
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return rsi.where(avg_gain.notna())


def bollinger_bands(close, period=20, num_std=2):
    middle = close.rolling(period).mean()
    std = close.rolling(period).std()
    return middle, middle + num_std * std, middle - num_std * std


# ── CLASSIFICATION ───────────────────────────────────────────────────────────

def classify(ohlc):
    """('mean_reverting' | 'trending' | 'neutral', avg ADX, autocorrelation).

    ohlc: DataFrame with High, Low, Close for the classification years only.
    """
    adx = calculate_adx(ohlc["High"], ohlc["Low"], ohlc["Close"])
    avg_adx = adx.tail(ADX_DAYS).mean()
    autocorr = ohlc["Close"].pct_change().autocorr(lag=1)
    if avg_adx < ADX_LEVEL and autocorr < 0:
        label = "mean_reverting"
    elif avg_adx > ADX_LEVEL and autocorr > 0:
        label = "trending"
    else:
        label = "neutral"
    return label, avg_adx, autocorr


# ── STRATEGIES ───────────────────────────────────────────────────────────────
# Each returns (buy, sell) True/False Series built from closes.

def rsi2_signals(close):
    rsi = calculate_rsi(close)
    return rsi < 10, rsi > 90


def macd_signals(close):
    macd_line = (close.ewm(span=12, adjust=False).mean()
                 - close.ewm(span=26, adjust=False).mean())
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    above, below = macd_line > signal_line, macd_line < signal_line
    buy = above & ~above.shift(1, fill_value=False)
    sell = below & ~below.shift(1, fill_value=False)
    warm = pd.Series(np.arange(len(close)) >= 26 + 9, index=close.index)
    return buy & warm, sell & warm


def bb_mean_rev_signals(close):
    middle, upper, lower = bollinger_bands(close)
    return close < lower, close > middle


STRATEGIES = {"rsi2": rsi2_signals, "macd": macd_signals,
              "bb_mean_rev": bb_mean_rev_signals}


# ── BACKTEST ─────────────────────────────────────────────────────────────────

def backtest(close, buy, sell):
    """Long-only. Signals on the close, the trade starts the NEXT day.

    Returns (daily strategy returns, list of closed-trade returns).
    """
    signal = pd.Series(np.nan, index=close.index)
    signal[buy] = 1
    signal[sell] = 0
    position = signal.ffill().fillna(0)
    held = position.shift(1).fillna(0)
    daily = close.pct_change().fillna(0) * held

    trades, start = [], None
    h, d = held.to_numpy(), daily.to_numpy()
    for i in range(len(h)):
        if h[i] == 1 and (i == 0 or h[i - 1] == 0):
            start = i
        if start is not None and i + 1 < len(h) and h[i + 1] == 0:
            trades.append(np.prod(1 + d[start:i + 1]) - 1)
            start = None
    return daily, trades   # a trade still open at the end isn't counted


def run(close, strategy):
    buy, sell = STRATEGIES[strategy](close)
    return backtest(close, buy, sell)


def stats(daily):
    """Total return and max drawdown of a daily-return Series."""
    equity = (1 + daily).cumprod()
    return equity.iloc[-1] - 1, (equity / equity.cummax() - 1).min()


def profit_factor(trades):
    wins = sum(t for t in trades if t > 0)
    losses = -sum(t for t in trades if t <= 0)
    return wins / losses if losses else np.nan


# ── DATA ─────────────────────────────────────────────────────────────────────

def download_ohlc(ticker, start=CLASSIFY_START, end=END):
    """Daily High/Low/Close adjusted for splits and dividends, via yfinance."""
    import yfinance as yf
    hist = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    if hist.empty:
        raise ValueError(f"no data for {ticker}")
    hist.index = hist.index.tz_localize(None)
    return hist[["High", "Low", "Close"]]


def get_sp500_tickers():
    """TODAY's S&P 500 list from Wikipedia.

    Survivorship bias: companies dropped from the index (often the losers)
    are missing, which flatters the results.
    """
    import requests
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    html = requests.get(url, headers={"User-Agent": "combine-backtest/1.0"},
                        timeout=30).text
    table = pd.read_html(StringIO(html))[0]
    return table["Symbol"].str.replace(".", "-", regex=False).tolist()


# ── PORTFOLIO ────────────────────────────────────────────────────────────────

def build(tickers, loader=download_ohlc, pause=0.5):
    """Classify and backtest every ticker.

    Returns (per-stock DataFrame, dict of daily-return DataFrames keyed by
    'combined', each strategy name and 'buy_hold'; one column per stock).
    Stocks without a full 2 years of classification data are skipped,
    because they can't be classified fairly.
    """
    rows = []
    daily = {k: {} for k in ["combined", *STRATEGIES, "buy_hold"]}
    for n, ticker in enumerate(tickers, 1):
        try:
            ohlc = loader(ticker)
            before = ohlc[ohlc.index < START]
            if len(before) < 450:
                raise ValueError("under 2 years of history before "
                                 f"{START[:4]}")
            label, adx, ac = classify(before)
            close = ohlc.loc[ohlc.index >= START, "Close"]
            row = {"ticker": ticker, "class": label, "avg_adx": adx,
                   "autocorr": ac, "strategy": ASSIGN[label]}
            for name in STRATEGIES:
                d, trades = run(close, name)
                daily[name][ticker] = d
                row[f"{name}_return"] = stats(d)[0]
                row[f"{name}_pf"] = profit_factor(trades)
            daily["combined"][ticker] = daily[ASSIGN[label]][ticker]
            row["combined_return"] = row[f"{ASSIGN[label]}_return"]
            daily["buy_hold"][ticker] = close.pct_change().fillna(0)
            row["buy_hold_return"] = close.iloc[-1] / close.iloc[0] - 1
            rows.append(row)
            print(f"[{n}/{len(tickers)}] {ticker}: {label} -> "
                  f"{ASSIGN[label]} {row['combined_return']:+.1%}")
        except Exception as e:  # missing, delisted or too new
            print(f"[{n}/{len(tickers)}] {ticker}: skipped ({e})")
        time.sleep(pause)  # be polite to Yahoo Finance
    frames = {k: pd.DataFrame(v) for k, v in daily.items()}
    return pd.DataFrame(rows), frames


def portfolio(daily_by_stock):
    """Equal weight across the stocks, rebalanced daily. A stock's slot
    earns nothing while its strategy is out of the market."""
    return daily_by_stock.fillna(0).mean(axis=1)


def summary_table(results, frames):
    rows = []
    for name in ["combined", *STRATEGIES, "buy_hold"]:
        ret = results[f"{name}_return"]
        total, dd = stats(portfolio(frames[name]))
        rows.append({"approach": name,
                     "stocks_profitable": (ret > 0).mean(),
                     "avg_stock_return": ret.mean(),
                     "portfolio_return": total,
                     "portfolio_max_dd": dd})
    return pd.DataFrame(rows)


def print_summary(results, frames):
    if results.empty:
        print("No results.")
        return
    print("\n" + "=" * 72)
    print(f"Stocks: {len(results)}  (classified on {CLASSIFY_START[:4]}-"
          f"{int(START[:4]) - 1}, backtested {START[:4]}-"
          f"{int(END[:4]) - 1})")
    counts = results["class"].value_counts()
    for label, strategy in ASSIGN.items():
        print(f"  {label:<15} {counts.get(label, 0):>4} stocks -> {strategy}")
    table = summary_table(results, frames)
    print("\napproach      profitable  avg stock  portfolio  max DD")
    for _, r in table.iterrows():
        print(f"{r['approach']:<13} {r['stocks_profitable']:>9.0%} "
              f"{r['avg_stock_return']:>+10.1%} {r['portfolio_return']:>+10.1%}"
              f" {r['portfolio_max_dd']:>7.1%}")
    print("=" * 72)


def print_single(ticker, ohlc):
    before = ohlc[ohlc.index < START]
    label, adx, ac = classify(before)
    close = ohlc.loc[ohlc.index >= START, "Close"]
    print(f"\n{ticker}: avg ADX {adx:.1f}, autocorrelation {ac:+.3f} "
          f"-> {label} -> {ASSIGN[label]}")
    for name in STRATEGIES:
        d, trades = run(close, name)
        total, dd = stats(d)
        mark = "  <- assigned" if name == ASSIGN[label] else ""
        print(f"  {name:<12} return {total:+7.1%}, {len(trades):>3} trades, "
              f"max DD {dd:.1%}{mark}")
    print(f"  buy & hold   return {close.iloc[-1] / close.iloc[0] - 1:+7.1%}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for t in sys.argv[1:]:
            print_single(t, download_ohlc(t))
        sys.exit()

    results, frames = build(get_sp500_tickers())
    results.to_csv("combined_results.csv", index=False)
    print_summary(results, frames)
    print("Saved combined_results.csv")

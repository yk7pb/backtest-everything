"""Bollinger Bands backtest: three strategies on one stock or the S&P 500.

From the Backtest Everything tutorial "I Backtested Bollinger Bands on
500 Stocks". Bands: 20-day simple moving average, plus and minus 2
standard deviations.

Strategies (long only, signals on the close, trade starts the NEXT day):
  - Mean reversion: buy when the close is below the lower band,
                    sell when it gets back above the middle band.
  - Breakout:       buy when the close is above the upper band,
                    sell when it falls below the middle band.
  - Squeeze:        like breakout, but only buy if the bands were unusually
                    narrow (band width in its bottom 20%) in the last 5 days.

RSI-2 (Tutorial #3) and MACD 12/26/9 (Tutorial #7) run on the same dates
for comparison, plus RSI-2 with a band-width FILTER: only take RSI-2 buys
when the bands are wider than usual.

Run:
  python bollinger_backtest.py              # SPY, then the S&P 500
  python bollinger_backtest.py SPY TSLA KO  # just these tickers

Educational code, not financial advice.
"""
import sys
import time
from io import StringIO

import numpy as np
import pandas as pd

START = "2019-01-01"
END = "2024-01-01"
PERIOD, NUM_STD = 20, 2
SQUEEZE_PCT = 0.20      # band width in its bottom 20% = squeeze
SQUEEZE_LOOKBACK = 125  # ...compared with the last ~6 months
SQUEEZE_RECENT = 5      # the squeeze must be within the last 5 days
FILTER_LOOKBACK = 252   # "wider than usual" = above the 1-year median
MIN_TRADES = 20         # fewer trades than this could just be luck


# ── INDICATORS ───────────────────────────────────────────────────────────────

def bollinger_bands(close, period=PERIOD, num_std=NUM_STD):
    """(middle, upper, lower, band width). Band width = (upper-lower)/middle."""
    middle = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    return middle, upper, lower, (upper - lower) / middle


def squeeze(width, pct=SQUEEZE_PCT, lookback=SQUEEZE_LOOKBACK):
    """True when band width is in the bottom `pct` of its own recent past.

    Uses only past data (a rolling window), so there's no look-ahead.
    """
    threshold = width.rolling(lookback).quantile(pct)
    return width <= threshold


def calculate_rsi(close, period=2):
    """RSI with simple rolling averages (same as Tutorial #3)."""
    delta = close.diff()
    avg_gain = delta.clip(lower=0).rolling(period).mean()
    avg_loss = (-delta).clip(lower=0).rolling(period).mean()
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return rsi.where(avg_gain.notna())


def calculate_macd(close, fast=12, slow=26, signal=9):
    """MACD line and signal line (same as Tutorial #7)."""
    macd_line = (close.ewm(span=fast, adjust=False).mean()
                 - close.ewm(span=slow, adjust=False).mean())
    return macd_line, macd_line.ewm(span=signal, adjust=False).mean()


# ── BACKTEST ─────────────────────────────────────────────────────────────────

def backtest(close, buy, sell, cost=0.0):
    """Long-only backtest from True/False buy and sell Series.

    cost: fraction of price paid on each entry and each exit.
    Returns (daily DataFrame, list of trades).
    """
    df = pd.DataFrame({"close": close.astype(float)})
    signal = pd.Series(np.nan, index=df.index)
    signal[buy] = 1
    signal[sell] = 0
    df["position"] = signal.ffill().fillna(0)

    # trade on the NEXT bar: yesterday's position earns today's return
    df["held"] = df["position"].shift(1).fillna(0)
    ret = df["close"].pct_change().fillna(0) * df["held"]
    held = df["held"]
    entry_day = (held == 1) & (held.shift(1, fill_value=0) == 0)
    exit_day = (held == 1) & (held.shift(-1) == 0)
    df["strategy_return"] = ret - (entry_day.astype(int)
                                   + exit_day.astype(int)) * cost
    df["equity"] = (1 + df["strategy_return"]).cumprod()

    # one trade = a run of consecutive held days
    trades = []
    start = None
    h = held.to_numpy()
    pos = df["position"].to_numpy()
    rets = df["strategy_return"].to_numpy()
    last = len(df) - 1
    for i in range(len(df)):
        if h[i] == 1 and (i == 0 or h[i - 1] == 0):
            start = i
        if start is not None and (i == last or h[i + 1] == 0):
            status = "open" if (i == last and pos[i] == 1) else "closed"
            trades.append({"entry": df.index[start], "exit": df.index[i],
                           "return": np.prod(1 + rets[start:i + 1]) - 1,
                           "status": status})
            start = None
    return df, trades


# ── STRATEGIES ───────────────────────────────────────────────────────────────
# Each returns (buy, sell) True/False Series.

def mean_reversion_signals(close):
    middle, upper, lower, _ = bollinger_bands(close)
    return close < lower, close > middle


def breakout_signals(close):
    middle, upper, lower, _ = bollinger_bands(close)
    return close > upper, close < middle


def squeeze_signals(close):
    middle, upper, lower, width = bollinger_bands(close)
    recent_squeeze = (squeeze(width).astype(int)
                      .rolling(SQUEEZE_RECENT, min_periods=1).max() == 1)
    return (close > upper) & recent_squeeze, close < middle


def rsi2_signals(close, buy_below=10, sell_above=90):
    rsi = calculate_rsi(close)
    return rsi < buy_below, rsi > sell_above


def rsi2_wide_band_signals(close, lookback=FILTER_LOOKBACK):
    """RSI-2, but only buy when band width is above its 1-year median,
    i.e. the stock just made a bigger-than-usual move."""
    buy, sell = rsi2_signals(close)
    width = bollinger_bands(close)[3]
    wide = width > width.rolling(lookback).median()
    return buy & wide, sell


def macd_signals(close):
    macd_line, signal_line = calculate_macd(close)
    above = macd_line > signal_line
    below = macd_line < signal_line
    buy = above & ~above.shift(1, fill_value=False)
    sell = below & ~below.shift(1, fill_value=False)
    warm = pd.Series(np.arange(len(close)) >= 26 + 9, index=close.index)
    return buy & warm, sell & warm


STRATEGIES = {
    "bb_mean_rev": mean_reversion_signals,
    "bb_breakout": breakout_signals,
    "bb_squeeze": squeeze_signals,
    "rsi2": rsi2_signals,
    "rsi2_bb_filter": rsi2_wide_band_signals,
    "macd": macd_signals,
}


def run(close, strategy, cost=0.0):
    buy, sell = STRATEGIES[strategy](close)
    return backtest(close, buy, sell, cost)


def summarize(df, trades):
    closed = [t["return"] for t in trades if t["status"] == "closed"]
    wins = [r for r in closed if r > 0]
    losses = [r for r in closed if r <= 0]
    if losses and sum(losses) != 0:
        pf = sum(wins) / -sum(losses)
    else:
        pf = np.inf if wins else np.nan
    equity = df["equity"]
    return {
        "total_return": equity.iloc[-1] - 1,
        "buy_hold_return": df["close"].iloc[-1] / df["close"].iloc[0] - 1,
        "trades": len(closed),
        "win_rate": len(wins) / len(closed) if closed else np.nan,
        "profit_factor": pf,
        "max_drawdown": (equity / equity.cummax() - 1).min(),
    }


# ── DATA ─────────────────────────────────────────────────────────────────────

def download_close(ticker, start=START, end=END):
    """Daily closes adjusted for splits and dividends, via yfinance."""
    import yfinance as yf
    hist = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    if hist.empty:
        raise ValueError(f"no data for {ticker}")
    close = hist["Close"]
    close.index = close.index.tz_localize(None)
    return close


def get_sp500_tickers():
    """TODAY's S&P 500 list from Wikipedia.

    Survivorship bias: companies dropped from the index (often the losers)
    are missing, which flatters the results.
    """
    import requests
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    html = requests.get(url, headers={"User-Agent": "bollinger-backtest/1.0"},
                        timeout=30).text
    table = pd.read_html(StringIO(html))[0]
    return table["Symbol"].str.replace(".", "-", regex=False).tolist()


# ── OUTPUT ───────────────────────────────────────────────────────────────────

def print_single(ticker, close):
    print(f"\n{ticker}, {START} to {END}")
    for name in STRATEGIES:
        s = summarize(*run(close, name))
        flag = "  (under 20 trades)" if s["trades"] < MIN_TRADES else ""
        print(f"  {name:<15} return {s['total_return']:+7.1%}, "
              f"{s['trades']:>3} trades, win rate {s['win_rate']:.0%}, "
              f"PF {s['profit_factor']:.2f}, "
              f"max DD {s['max_drawdown']:.1%}{flag}")
    print(f"  {'buy & hold':<15} return {s['buy_hold_return']:+7.1%}")


def scan(tickers, loader=download_close, pause=0.5):
    """Every strategy on every ticker. Bad or missing tickers are skipped."""
    rows = []
    for n, ticker in enumerate(tickers, 1):
        try:
            close = loader(ticker)
            row = {"ticker": ticker}
            for name in STRATEGIES:
                s = summarize(*run(close, name))
                row[f"{name}_return"] = s["total_return"]
                row[f"{name}_pf"] = s["profit_factor"]
                row[f"{name}_trades"] = s["trades"]
            row["buy_hold_return"] = s["buy_hold_return"]
            rows.append(row)
            print(f"[{n}/{len(tickers)}] {ticker}: BB mean rev "
                  f"{row['bb_mean_rev_return']:+.1%}  RSI-2 "
                  f"{row['rsi2_return']:+.1%}")
        except Exception as e:  # missing or delisted tickers
            print(f"[{n}/{len(tickers)}] {ticker}: skipped ({e})")
        time.sleep(pause)  # be polite to Yahoo Finance
    return pd.DataFrame(rows)


def print_scan(results):
    if results.empty:
        print("No results.")
        return
    n = len(results)
    print("\n" + "=" * 72)
    print(f"Stocks tested: {n}")
    for name in STRATEGIES:
        ret = results[f"{name}_return"]
        pf = results[f"{name}_pf"]
        few = (results[f"{name}_trades"] < MIN_TRADES).mean()
        print(f"{name:>15}: {(ret > 0).mean():4.0%} profitable, average "
              f"{ret.mean():+7.1%}, median PF {pf.median():.2f}, "
              f"{few:4.0%} with under {MIN_TRADES} trades")
    for name in ["bb_mean_rev", "bb_breakout"]:
        top = results.nlargest(5, f"{name}_return")["ticker"].tolist()
        print(f"Top {name} stocks: {', '.join(top)}")
    print("=" * 72)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for t in sys.argv[1:]:
            print_single(t, download_close(t))
        sys.exit()

    print_single("SPY", download_close("SPY"))
    results = scan(get_sp500_tickers())
    results.to_csv("bollinger_results.csv", index=False)
    print_scan(results)
    print("Saved bollinger_results.csv")

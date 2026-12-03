"""MACD crossover backtest: one stock, the S&P 500, and a fair optimization.

From the Backtest Everything tutorial "I Backtested MACD on 500 Stocks".
Rules:
  - Buy when the MACD line crosses ABOVE the signal line.
  - Sell when it crosses BELOW.
  - Long only. Signals use the close, so the trade starts the NEXT day.

Every stock is also run through RSI-2 (Tutorial #3) on the same dates, so
you can see which stocks suit which strategy.

Run:
  python macd_backtest.py              # SPY, optimize on SPY, then S&P 500
  python macd_backtest.py SPY TSLA KO  # just these tickers

Educational code, not financial advice.
"""
import itertools
import sys
import time
from io import StringIO

import numpy as np
import pandas as pd

START = "2019-01-01"
END = "2024-01-01"
FAST, SLOW, SIGNAL = 12, 26, 9

# The 64 combinations from the video
FASTS = [8, 10, 12, 15]
SLOWS = [20, 26, 30, 35]
SIGNALS = [5, 7, 9, 12]


# ── INDICATORS ───────────────────────────────────────────────────────────────

def calculate_macd(close, fast=FAST, slow=SLOW, signal=SIGNAL):
    """MACD line, signal line and histogram.

    adjust=False is the standard EMA most charting platforms use.
    """
    fast_ema = close.ewm(span=fast, adjust=False).mean()
    slow_ema = close.ewm(span=slow, adjust=False).mean()
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line, macd_line - signal_line


def crossovers(macd_line, signal_line):
    """(bullish, bearish): True only on the day of the cross.

    Bullish = MACD above the signal today, at or below it yesterday.
    """
    above = macd_line > signal_line
    was_above = above.shift(1, fill_value=False)
    below = macd_line < signal_line
    was_below = below.shift(1, fill_value=False)
    return above & ~was_above, below & ~was_below


def calculate_rsi(close, period=2):
    """RSI with simple rolling averages (same as Tutorial #3)."""
    delta = close.diff()
    avg_gain = delta.clip(lower=0).rolling(period).mean()
    avg_loss = (-delta).clip(lower=0).rolling(period).mean()
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return rsi.where(avg_gain.notna())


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


def run_macd(close, fast=FAST, slow=SLOW, signal=SIGNAL, cost=0.0):
    """MACD crossover strategy. Crosses during the warm-up are ignored,
    because the EMAs haven't settled yet."""
    macd_line, signal_line, _ = calculate_macd(close, fast, slow, signal)
    buy, sell = crossovers(macd_line, signal_line)
    warm = pd.Series(np.arange(len(close)) >= slow + signal, index=close.index)
    return backtest(close, buy & warm, sell & warm, cost)


def run_rsi2(close, buy_below=10, sell_above=90, cost=0.0):
    rsi = calculate_rsi(close)
    return backtest(close, rsi < buy_below, rsi > sell_above, cost)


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
        "avg_win": np.mean(wins) if wins else np.nan,
        "avg_loss": np.mean(losses) if losses else np.nan,
        "profit_factor": pf,
        "max_drawdown": (equity / equity.cummax() - 1).min(),
    }


# ── OPTIMIZATION ─────────────────────────────────────────────────────────────

def optimize(close, fasts=FASTS, slows=SLOWS, signals=SIGNALS):
    """Total return for every (fast, slow, signal) combination, best first.
    Combinations where fast >= slow are skipped."""
    rows = []
    for f, s, g in itertools.product(fasts, slows, signals):
        if f >= s:
            continue
        r = summarize(*run_macd(close, f, s, g))
        rows.append({"fast": f, "slow": s, "signal": g, **r})
    return pd.DataFrame(rows).sort_values("total_return", ascending=False,
                                          ignore_index=True)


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
    html = requests.get(url, headers={"User-Agent": "macd-backtest/1.0"},
                        timeout=30).text
    table = pd.read_html(StringIO(html))[0]
    return table["Symbol"].str.replace(".", "-", regex=False).tolist()


# ── MANY STOCKS ──────────────────────────────────────────────────────────────

def scan(tickers, params=None, loader=download_close, pause=0.5):
    """MACD (default and any extra `params`) plus RSI-2 on each ticker.

    params: dict of name -> (fast, slow, signal) to test besides 12/26/9.
    """
    params = {"macd": (FAST, SLOW, SIGNAL), **(params or {})}
    rows = []
    for n, ticker in enumerate(tickers, 1):
        try:
            close = loader(ticker)
            row = {"ticker": ticker}
            for name, p in params.items():
                r = summarize(*run_macd(close, *p))
                row[f"{name}_return"] = r["total_return"]
                row[f"{name}_pf"] = r["profit_factor"]
            r = summarize(*run_rsi2(close))
            row["rsi2_return"] = r["total_return"]
            row["rsi2_pf"] = r["profit_factor"]
            row["buy_hold_return"] = r["buy_hold_return"]
            rows.append(row)
            print(f"[{n}/{len(tickers)}] {ticker}: MACD "
                  f"{row['macd_return']:+.1%}  RSI-2 {row['rsi2_return']:+.1%}")
        except Exception as e:  # missing or delisted tickers
            print(f"[{n}/{len(tickers)}] {ticker}: skipped ({e})")
        time.sleep(pause)  # be polite to Yahoo Finance
    return pd.DataFrame(rows)


def print_scan(results):
    if results.empty:
        print("No results.")
        return
    n = len(results)
    print("\n" + "=" * 56)
    print(f"Stocks tested: {n}")
    names = [c[:-7] for c in results.columns if c.endswith("_return")
             and c != "buy_hold_return"]
    for name in names:
        ret, pf = results[f"{name}_return"], results[f"{name}_pf"]
        print(f"{name:>12}: {(ret > 0).mean():.0%} profitable, average "
              f"{ret.mean():+.1%}, median PF {pf.median():.2f}")
    macd_won = (results["macd_return"] > results["rsi2_return"]).sum()
    print(f"MACD beat RSI-2 on {macd_won} of {n} stocks")
    top = results.nlargest(5, "macd_return")["ticker"].tolist()
    print(f"Top MACD stocks:  {', '.join(top)}")
    top = results.nlargest(5, "rsi2_return")["ticker"].tolist()
    print(f"Top RSI-2 stocks: {', '.join(top)}")
    print("=" * 56)


def print_single(ticker, close):
    print(f"\n{ticker}, {START} to {END}")
    for name, (df, trades) in [("MACD 12/26/9", run_macd(close)),
                               ("RSI-2", run_rsi2(close))]:
        s = summarize(df, trades)
        print(f"  {name:<12} return {s['total_return']:+.1%}, "
              f"{s['trades']} trades, win rate {s['win_rate']:.0%}, "
              f"avg win {s['avg_win']:+.1%}, avg loss {s['avg_loss']:+.1%}, "
              f"PF {s['profit_factor']:.2f}, "
              f"max DD {s['max_drawdown']:.1%}")
    print(f"  Buy & hold   return {s['buy_hold_return']:+.1%}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for t in sys.argv[1:]:
            print_single(t, download_close(t))
        sys.exit()

    spy = download_close("SPY")
    print_single("SPY", spy)

    # Optimize on SPY only, then see if the best combo holds up elsewhere.
    grid = optimize(spy)
    print(f"\nTop 5 of {len(grid)} MACD settings on SPY:")
    print(grid.head(5)[["fast", "slow", "signal", "total_return",
                        "profit_factor"]].to_string(index=False))
    best = tuple(int(x) for x in grid.loc[0, ["fast", "slow", "signal"]])

    results = scan(get_sp500_tickers(),
                   params={"best_on_spy": best})
    results.to_csv("macd_results.csv", index=False)
    print(f"\n'best_on_spy' = {best[0]}/{best[1]}/{best[2]}, chosen on SPY "
          "alone. If it barely beats 12/26/9\non the other stocks, the "
          "optimization was curve fitting.")
    print_scan(results)
    print("Saved macd_results.csv")

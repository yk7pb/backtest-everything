"""RSI-2 mean reversion backtest: one stock, or every stock in the S&P 500.

Rules (from the Backtest Everything tutorial):
  - Buy when RSI(2) closes below 10.
  - Sell when RSI(2) closes above 90.
  - Long only. Signals use the close, so the trade starts the NEXT day
    (position is shifted by one day to avoid look-ahead bias).

Run:
  python rsi2_backtest.py            # SPY, then the full S&P 500 scan
  python rsi2_backtest.py SPY AAPL   # just these tickers

Educational code, not financial advice.
"""
import sys
import time
from io import StringIO

import numpy as np
import pandas as pd

START = "2019-01-01"
END = "2024-01-01"
BUY_BELOW = 10
SELL_ABOVE = 90


# ── RSI ──────────────────────────────────────────────────────────────────────

def calculate_rsi(close, period=2):
    """RSI using a simple rolling average of gains and losses.

    (Wilder's original RSI uses an exponential average; for period 2 the
    signals are very similar. Swap .rolling(...).mean() for
    .ewm(alpha=1/period, adjust=False).mean() to get Wilder's version.)
    """
    delta = close.diff()
    gains = delta.clip(lower=0)      # keeps the first NaN, so the
    losses = (-delta).clip(lower=0)  # first `period` days have no RSI
    avg_gain = gains.rolling(period).mean()
    avg_loss = losses.rolling(period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - 100 / (1 + rs)
    # no losses in the window -> RSI 100; flat window -> RSI 50
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return rsi.where(avg_gain.notna())


# ── BACKTEST ─────────────────────────────────────────────────────────────────

def run_rsi_strategy(close, period=2, buy_below=BUY_BELOW,
                     sell_above=SELL_ABOVE, cost=0.0):
    """Backtest RSI mean reversion on a series of closing prices.

    cost: fraction of price paid on each entry and each exit
          (0.0005 = 0.05%). Default 0 to match the video.
    Returns (daily DataFrame, list of trades).
    """
    df = pd.DataFrame({"close": close.astype(float)})
    df["rsi"] = calculate_rsi(df["close"], period)

    # signal: 1 = buy, -1 = sell, 0 = do nothing
    df["signal"] = 0
    df.loc[df["rsi"] < buy_below, "signal"] = 1
    df.loc[df["rsi"] > sell_above, "signal"] = -1

    # position: 1 after a buy signal until a sell signal, else 0
    pos = df["signal"].replace({0: np.nan, -1: 0})
    df["position"] = pos.ffill().fillna(0)

    # trade on the NEXT bar: yesterday's position earns today's return
    df["held"] = df["position"].shift(1).fillna(0)
    df["return"] = df["close"].pct_change().fillna(0)
    df["strategy_return"] = df["return"] * df["held"]

    # trading cost: charged on the first and last day of each trade
    held = df["held"]
    entry_day = (held == 1) & (held.shift(1, fill_value=0) == 0)
    exit_day = (held == 1) & (held.shift(-1) == 0)
    df["strategy_return"] -= (entry_day.astype(int) + exit_day.astype(int)) * cost

    df["equity"] = (1 + df["strategy_return"]).cumprod()

    # individual trades: a run of consecutive held days
    trades = []
    entry_i = None
    held = df["held"].to_numpy()
    position = df["position"].to_numpy()
    rets = df["strategy_return"].to_numpy()
    last = len(df) - 1
    for i in range(len(df)):
        if held[i] == 1 and (i == 0 or held[i - 1] == 0):
            entry_i = i
        if entry_i is None:
            continue
        if i == last or held[i + 1] == 0:
            # no sell signal by the last close = still open
            status = "open" if (i == last and position[i] == 1) else "closed"
            trades.append({"entry": df.index[entry_i], "exit": df.index[i],
                           "return": np.prod(1 + rets[entry_i:i + 1]) - 1,
                           "days": i - entry_i + 1, "status": status})
            entry_i = None
    return df, trades


def summarize(df, trades):
    """Total return, buy & hold, trade stats and max drawdown."""
    closed = [t["return"] for t in trades if t["status"] == "closed"]
    wins = [r for r in closed if r > 0]
    losses = [r for r in closed if r <= 0]
    gross_win = sum(wins)
    gross_loss = -sum(losses)
    if gross_loss > 0:
        profit_factor = gross_win / gross_loss
    else:
        profit_factor = np.inf if gross_win > 0 else np.nan
    equity = df["equity"]
    drawdown = equity / equity.cummax() - 1
    return {
        "total_return": equity.iloc[-1] - 1,
        "buy_hold_return": df["close"].iloc[-1] / df["close"].iloc[0] - 1,
        "trades": len(closed),
        "open_trades": len(trades) - len(closed),
        "win_rate": len(wins) / len(closed) if closed else np.nan,
        "profit_factor": profit_factor,
        "avg_trade": np.mean(closed) if closed else np.nan,
        "time_in_market": df["held"].mean(),
        "max_drawdown": drawdown.min(),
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


def backtest_rsi(ticker, start=START, end=END, **kw):
    df, trades = run_rsi_strategy(download_close(ticker, start, end), **kw)
    return summarize(df, trades)


def get_sp500_tickers():
    """TODAY's S&P 500 list from Wikipedia.

    Note: this list has survivorship bias. Companies that were dropped from
    the index (often the losers) are missing, which flatters the results.
    For a clean test, use the index members as of your start date.
    """
    import requests
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    html = requests.get(url, headers={"User-Agent": "rsi2-backtest/1.0"},
                        timeout=30).text
    table = pd.read_html(StringIO(html))[0]
    # yfinance uses BRK-B, not BRK.B
    return table["Symbol"].str.replace(".", "-", regex=False).tolist()


def scan(tickers, start=START, end=END, pause=0.5):
    results = []
    for n, ticker in enumerate(tickers, 1):
        try:
            stats = backtest_rsi(ticker, start, end)
            results.append({"ticker": ticker, **stats})
            print(f"[{n}/{len(tickers)}] {ticker}: "
                  f"{stats['total_return']:+.1%}")
        except Exception as e:  # missing or delisted tickers
            print(f"[{n}/{len(tickers)}] {ticker}: skipped ({e})")
        time.sleep(pause)  # be polite to Yahoo Finance
    return pd.DataFrame(results)


def print_scan(results):
    if results.empty:
        print("No results.")
        return
    profitable = (results["total_return"] > 0).sum()
    beat_bh = (results["total_return"] > results["buy_hold_return"]).sum()
    n = len(results)
    print("\n" + "=" * 50)
    print(f"Stocks tested:        {n}")
    print(f"Profitable:           {profitable} ({profitable / n:.0%})")
    print(f"Beat buy & hold:      {beat_bh} ({beat_bh / n:.0%})")
    print(f"Average return:       {results['total_return'].mean():+.1%}")
    print(f"Median return:        {results['total_return'].median():+.1%}")
    print(f"Median profit factor: {results['profit_factor'].median():.2f}")
    best = results.loc[results["total_return"].idxmax()]
    worst = results.loc[results["total_return"].idxmin()]
    print(f"Best:  {best['ticker']} {best['total_return']:+.1%}")
    print(f"Worst: {worst['ticker']} {worst['total_return']:+.1%}")
    print("=" * 50)


def print_single(ticker, s):
    print(f"\n{ticker} RSI-2, {START} to {END}")
    print(f"  Strategy return: {s['total_return']:+.1%}")
    print(f"  Buy & hold:      {s['buy_hold_return']:+.1%}")
    print(f"  Trades:          {s['trades']} (+{s['open_trades']} open)")
    print(f"  Win rate:        {s['win_rate']:.1%}")
    print(f"  Profit factor:   {s['profit_factor']:.2f}")
    print(f"  Time in market:  {s['time_in_market']:.0%}")
    print(f"  Max drawdown:    {s['max_drawdown']:.1%}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for t in sys.argv[1:]:
            print_single(t, backtest_rsi(t))
    else:
        print_single("SPY", backtest_rsi("SPY"))
        results = scan(get_sp500_tickers())
        results.to_csv("rsi2_results.csv", index=False)
        print_scan(results)
        print("Saved rsi2_results.csv")

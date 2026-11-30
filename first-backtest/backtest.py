"""Your first backtest: 50/200-day moving average crossover on SPY.

From the Backtest Everything tutorial "How to Backtest ANY Trading Strategy
in Python". The framework is always the same:

    1. download data   2. calculate an indicator
    3. generate a signal   4. measure the returns

To test your own idea, write a new signal function (see rsi_signal below)
and pass it to backtest().

Run:  python backtest.py
Educational code, not financial advice.
"""
import pandas as pd
import yfinance as yf

TICKER = "SPY"
START = "2019-01-01"
END = "2024-01-01"


# ── STEP 1: DATA ─────────────────────────────────────────────────────────────

def get_data(ticker=TICKER, start=START, end=END):
    """Daily prices from Yahoo Finance (adjusted for splits and dividends)."""
    data = yf.download(ticker, start=start, end=end, auto_adjust=True,
                       progress=False)
    if data.empty:
        raise ValueError(f"No data for {ticker}. Try: pip install -U yfinance")
    # newer yfinance versions return two header rows (field, ticker)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


# ── STEPS 2-3: INDICATOR + SIGNAL ────────────────────────────────────────────
# A signal function returns 1 on days you want to be in the trade, 0 otherwise.

def sma_crossover_signal(data, fast=50, slow=200):
    """Golden cross / death cross: in the market while SMA fast > SMA slow."""
    data["SMA_fast"] = data["Close"].rolling(fast).mean()
    data["SMA_slow"] = data["Close"].rolling(slow).mean()
    signal = pd.Series(0, index=data.index)
    signal[data["SMA_fast"] > data["SMA_slow"]] = 1
    return signal


def rsi_signal(data, period=2, buy_below=10, sell_above=90):
    """Example of swapping in your own strategy: RSI-2 mean reversion.

    Buy when RSI drops below 10, stay in until RSI goes above 90.
    """
    delta = data["Close"].diff()
    avg_gain = delta.clip(lower=0).rolling(period).mean()
    avg_loss = (-delta).clip(lower=0).rolling(period).mean()
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)  # inf/NaN handled below
    rsi = rsi.where(avg_loss != 0, 100)
    data["RSI"] = rsi
    signal = pd.Series(float("nan"), index=data.index)
    signal[rsi < buy_below] = 1
    signal[rsi > sell_above] = 0
    return signal.ffill().fillna(0).astype(int)


# ── STEP 4: BACKTEST ─────────────────────────────────────────────────────────

def backtest(data, signal_fn=sma_crossover_signal, **params):
    """Run a signal function on the data and return a dict of results."""
    data = data.copy()
    data["signal"] = signal_fn(data, **params)
    data["daily_return"] = data["Close"].pct_change().fillna(0)

    # shift(1): trade on YESTERDAY's signal. Without it you'd be using
    # today's close to decide today's trade, which is look-ahead bias.
    data["position"] = data["signal"].shift(1).fillna(0)
    data["strategy_return"] = data["daily_return"] * data["position"]

    # compound the daily returns (the video adds them up to keep it simple;
    # compounding is the accurate way and is what a real account does)
    data["equity"] = (1 + data["strategy_return"]).cumprod()
    data["buy_hold"] = (1 + data["daily_return"]).cumprod()

    trades = list_trades(data)
    closed = [t for t in trades if not t["open"]]
    wins = [t["return"] for t in closed if t["return"] > 0]
    losses = [t["return"] for t in closed if t["return"] <= 0]

    if losses and sum(losses) != 0:
        profit_factor = sum(wins) / abs(sum(losses))
    else:
        profit_factor = float("inf") if wins else float("nan")

    drawdown = data["equity"] / data["equity"].cummax() - 1

    return {
        "strategy_return": data["equity"].iloc[-1] - 1,
        "buy_hold_return": data["buy_hold"].iloc[-1] - 1,
        "trades": len(closed),
        "open_trade": len(trades) - len(closed),
        "win_rate": len(wins) / len(closed) if closed else float("nan"),
        "avg_win": sum(wins) / len(wins) if wins else 0.0,
        "avg_loss": sum(losses) / len(losses) if losses else 0.0,
        "profit_factor": profit_factor,
        "max_drawdown": drawdown.min(),
        "data": data,
        "trade_list": trades,
    }


def list_trades(data):
    """One entry per trade: from the first day in the market to the last.

    Win rate is counted per TRADE, not per day. A trade is still "open"
    if the signal never turned off before the data ended.
    """
    trades = []
    pos = data["position"].tolist()
    rets = data["strategy_return"].tolist()
    signal = data["signal"].tolist()
    start = None
    for i, p in enumerate(pos):
        if p == 1 and (i == 0 or pos[i - 1] == 0):
            start = i
        last = i == len(pos) - 1
        if start is not None and (last or pos[i + 1] == 0):
            growth = 1.0
            for r in rets[start:i + 1]:
                growth *= 1 + r
            trades.append({"entry": data.index[start], "exit": data.index[i],
                           "return": growth - 1,
                           "open": last and signal[i] == 1})
            start = None
    return trades


def print_results(name, r):
    print(f"\n{name}")
    print(f"  Strategy return:  {r['strategy_return']:+.1%}")
    print(f"  Buy & hold:       {r['buy_hold_return']:+.1%}")
    print(f"  Trades:           {r['trades']}"
          + (" (+1 still open)" if r["open_trade"] else ""))
    print(f"  Win rate:         {r['win_rate']:.0%}")
    print(f"  Avg win / loss:   {r['avg_win']:+.1%} / {r['avg_loss']:+.1%}")
    print(f"  Profit factor:    {r['profit_factor']:.2f}")
    print(f"  Max drawdown:     {r['max_drawdown']:.1%}")


if __name__ == "__main__":
    data = get_data()
    print(data.head())

    print_results(f"{TICKER} 50/200 SMA crossover, {START} to {END}",
                  backtest(data))

    # Step 5: make it your own. Try other averages...
    for fast, slow in [(10, 30), (20, 50), (5, 20)]:
        print_results(f"{TICKER} {fast}/{slow} SMA crossover",
                      backtest(data, fast=fast, slow=slow))

    # ...or a completely different strategy
    print_results(f"{TICKER} RSI-2", backtest(data, rsi_signal))

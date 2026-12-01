"""Which filters actually improve a strategy? Test them against a baseline.

From the Backtest Everything tutorial "Most Trading Filters Make It WORSE".
Strategy: RSI-2 on SPY (buy RSI(2) below 10, sell above 90), long only.
Filters tested:  VIX level, trend (price above SMA 200 / 50), volume
spike, day of week.

A filter only decides whether you may ENTER. Exits are never filtered: once
you're in, you sell on the normal RSI-2 exit.

Run:  python filters.py
Educational code, not financial advice.
"""
import os

import numpy as np
import pandas as pd

TICKER = "SPY"
START = "2019-01-01"
END = "2024-01-01"
BUY_BELOW = 10
SELL_ABOVE = 90
MIN_TRADES = 20   # fewer trades than this = too little data to trust
# A second period the results haven't seen. A filter that only works in
# one of the two periods was probably luck.
RETEST_START = "2014-01-01"
RETEST_END = "2019-01-01"


# ── DATA ─────────────────────────────────────────────────────────────────────

def get_prices(ticker=TICKER, start=START, end=END):
    """Daily OHLCV from yfinance, adjusted for splits and dividends."""
    import yfinance as yf
    data = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    if data.empty:
        raise ValueError(f"No data for {ticker}. Try: pip install -U yfinance")
    data.index = data.index.tz_localize(None)
    return data


def get_vix(start=START, end=END):
    """VIX daily close. Uses FRED (VIXCLS) if FRED_API_KEY is set,
    otherwise Yahoo Finance (^VIX), which needs no key."""
    if os.environ.get("FRED_API_KEY"):
        from fredapi import Fred
        vix = Fred(api_key=os.environ["FRED_API_KEY"]).get_series(
            "VIXCLS", observation_start=start, observation_end=end)
        return vix.dropna().rename("vix")
    return get_prices("^VIX", start, end)["Close"].rename("vix")


# ── STRATEGY ─────────────────────────────────────────────────────────────────

def calculate_rsi(close, period=2):
    """RSI with simple rolling averages (same as Tutorial #3)."""
    delta = close.diff()
    avg_gain = delta.clip(lower=0).rolling(period).mean()
    avg_loss = (-delta).clip(lower=0).rolling(period).mean()
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return rsi.where(avg_gain.notna())


def backtest(data, allow=None, buy_below=BUY_BELOW, sell_above=SELL_ABOVE):
    """RSI-2 backtest. `allow` is a True/False Series: entries only happen
    on days it's True. Returns a dict of results."""
    close = data["Close"].astype(float)
    rsi = calculate_rsi(close)
    if allow is None:
        allow = pd.Series(True, index=data.index)
    allow = allow.reindex(data.index).fillna(False).astype(bool)

    signal = pd.Series(np.nan, index=data.index)
    signal[(rsi < buy_below) & allow] = 1
    signal[rsi > sell_above] = 0          # exits are never filtered
    position = signal.ffill().fillna(0)

    held = position.shift(1).fillna(0)    # trade on the NEXT bar
    returns = close.pct_change().fillna(0) * held
    equity = (1 + returns).cumprod()

    # one trade = a run of consecutive held days (still open at the end
    # of the data = not counted)
    trades = []
    start = None
    h = held.to_numpy()
    for i in range(len(h)):
        if h[i] == 1 and (i == 0 or h[i - 1] == 0):
            start = i
        if start is not None and (i == len(h) - 1 or h[i + 1] == 0):
            if not (i == len(h) - 1 and position.iloc[i] == 1):
                trades.append(np.prod(1 + returns.iloc[start:i + 1]) - 1)
            start = None

    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    if losses and sum(losses) != 0:
        pf = sum(wins) / abs(sum(losses))
    else:
        pf = np.inf if wins else np.nan
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades) if trades else np.nan,
        "total_return": equity.iloc[-1] - 1,
        "profit_factor": pf,
        "max_drawdown": (equity / equity.cummax() - 1).min(),
    }


# ── FILTERS ──────────────────────────────────────────────────────────────────
# Each filter returns True on days you're allowed to enter.

def vix_filter(vix, index, low=None, high=None):
    """Allow entries when low <= VIX < high (either side can be None).

    The VIX is the same day's close. That's fine: the RSI-2 signal also
    uses the close, and the trade starts the next day.
    """
    v = vix.reindex(index).ffill()
    ok = pd.Series(True, index=index)
    if low is not None:
        ok &= v >= low
    if high is not None:
        ok &= v < high
    return ok & v.notna()


def trend_filter(close, sma=200):
    """Allow entries only when price is above its moving average."""
    return close > close.rolling(sma).mean()   # False during warm-up


def volume_filter(volume, min_ratio=1.5, window=20):
    """Allow entries only when volume is min_ratio x its 20-day average."""
    return volume / volume.rolling(window).mean() >= min_ratio


def day_filter(index, days):
    """Allow entries only on these weekdays (0=Monday ... 4=Friday).

    The day is the SIGNAL day; the trade starts the next trading day.
    """
    return pd.Series(index.dayofweek.isin(days), index=index)


def random_day_filter(index, fraction=0.2, seed=0):
    """Allow entries on a random `fraction` of days (0.2 = 1 day in 5).

    A control: if random days beat the baseline as often as "Monday only"
    does, the day of the week isn't what's helping.
    """
    rng = np.random.default_rng(seed)
    return pd.Series(rng.random(len(index)) < fraction, index=index)


def random_control(data, runs=100, fraction=0.2, min_trades=MIN_TRADES):
    """Backtest `runs` random-day filters. Returns the median profit factor
    and the share that beat the baseline's profit factor."""
    base_pf = backtest(data)["profit_factor"]
    pfs = []
    for seed in range(runs):
        r = backtest(data, random_day_filter(data.index, fraction, seed))
        if r["trades"] >= min_trades:
            pfs.append(r["profit_factor"])
    pfs = np.array(pfs)
    return {"runs": len(pfs), "median_pf": float(np.median(pfs)),
            "beat_baseline": float((pfs > base_pf).mean())}


# ── COMPARE ──────────────────────────────────────────────────────────────────

def all_filters(data, vix=None):
    """Every filter from the video, by name."""
    idx, close, vol = data.index, data["Close"], data["Volume"]
    tests = {"No filter (baseline)": None}
    if vix is not None:
        tests.update({
            "VIX below 15": vix_filter(vix, idx, high=15),
            "VIX 15-25": vix_filter(vix, idx, 15, 25),
            "VIX 25-30": vix_filter(vix, idx, 25, 30),
            "VIX above 30": vix_filter(vix, idx, low=30),
            "VIX 15 and up": vix_filter(vix, idx, low=15),
        })
    tests.update({
        "Above SMA 200": trend_filter(close, 200),
        "Above SMA 50": trend_filter(close, 50),
        "Volume 1.5x avg": volume_filter(vol, 1.5),
        "Volume 2x avg": volume_filter(vol, 2.0),
        "Volume 3x avg": volume_filter(vol, 3.0),
    })
    for n, day in enumerate(["Monday", "Tuesday", "Wednesday", "Thursday",
                             "Friday"]):
        tests[f"{day} only"] = day_filter(idx, [n])
    tests["Mid-week (Tue-Thu)"] = day_filter(idx, [1, 2, 3])
    tests["Avoid Monday"] = day_filter(idx, [1, 2, 3, 4])
    tests["Avoid Friday"] = day_filter(idx, [0, 1, 2, 3])
    return tests


def compare(data, tests, min_trades=MIN_TRADES):
    """Backtest each filter and compare it with the baseline."""
    rows = []
    for name, allow in tests.items():
        r = backtest(data, allow)
        rows.append({"filter": name, **r})
    df = pd.DataFrame(rows).set_index("filter")
    base = df.iloc[0]
    verdict = []
    for name, r in df.iterrows():
        if name == df.index[0]:
            verdict.append("BASELINE")
        elif r["trades"] < min_trades:
            verdict.append("TOO FEW TRADES")
        elif (r["total_return"] > base["total_return"]
              and r["profit_factor"] > base["profit_factor"]):
            verdict.append("BETTER")
        elif r["profit_factor"] > base["profit_factor"]:
            verdict.append("FEWER, BETTER TRADES")
        else:
            verdict.append("NO HELP")
    df["verdict"] = verdict
    return df


def print_table(df):
    out = df.copy()
    out["win_rate"] = out["win_rate"].map("{:.0%}".format)
    out["total_return"] = out["total_return"].map("{:+.1%}".format)
    out["profit_factor"] = out["profit_factor"].map("{:.2f}".format)
    out["max_drawdown"] = out["max_drawdown"].map("{:.1%}".format)
    print(out.to_string())


def run_period(ticker, start, end):
    data = get_prices(ticker, start, end)
    try:
        vix = get_vix(start, end)
    except Exception as e:  # no VIX = skip the VIX rows
        print(f"VIX download failed ({e}); skipping the VIX filters.")
        vix = None
    result = compare(data, all_filters(data, vix))
    print(f"\n{ticker} RSI-2, {start} to {end}")
    print_table(result)
    c = random_control(data)
    print(f"Control: {c['runs']} filters on RANDOM 1-in-5 days. Median "
          f"profit factor {c['median_pf']:.2f} (baseline "
          f"{result['profit_factor'].iloc[0]:.2f}); "
          f"{c['beat_baseline']:.0%} beat the baseline.")
    return result


if __name__ == "__main__":
    print(f"A filter needs at least {MIN_TRADES} trades to count.")
    main = run_period(TICKER, START, END)
    retest = run_period(TICKER, RETEST_START, RETEST_END)

    # Test ~20 filters and a few will win by luck. Keep only the ones
    # that beat the baseline's profit factor in BOTH periods.
    def beats(df):
        ok = df["trades"] >= MIN_TRADES
        return ok & (df["profit_factor"] > df["profit_factor"].iloc[0])

    both = beats(main) & beats(retest.reindex(main.index)).fillna(False)
    names = [n for n in main.index[1:] if both[n]]
    print("\nBeat the baseline profit factor in BOTH periods:")
    print("  " + (", ".join(names) if names else "none"))
    print("\nA one-day filter skips 4 days in 5, so compare single days with "
          "the RANDOM 1-in-5 control,\nnot the baseline. If random days do "
          "about as well, the weekday isn't what helps.")

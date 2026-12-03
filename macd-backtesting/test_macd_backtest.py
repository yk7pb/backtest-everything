"""Tests for macd_backtest.py on made-up prices (no internet needed).

Run:  python -m pytest test_macd_backtest.py -q
"""
import math

import numpy as np
import pandas as pd

from macd_backtest import (backtest, calculate_macd, crossovers, optimize,
                           run_macd, run_rsi2, scan, summarize)


def series(prices):
    return pd.Series(prices, dtype=float,
                     index=pd.bdate_range("2024-01-01", periods=len(prices)))


# Falls for 60 days, rises for 60, falls for 60: MACD crosses up once
# near the bottom and down once near the top.
WAVE = list(np.linspace(150, 100, 60)) + list(np.linspace(100, 160, 60)) \
    + list(np.linspace(160, 110, 60))


def test_macd_matches_pandas_ema():
    close = series(WAVE)
    m, s, h = calculate_macd(close, 12, 26, 9)
    ema = lambda x, n: x.ewm(span=n, adjust=False).mean()  # noqa: E731
    assert np.allclose(m, ema(close, 12) - ema(close, 26))
    assert np.allclose(s, ema(m, 9))
    assert np.allclose(h, m - s)


def test_flat_prices_have_zero_macd():
    m, s, h = calculate_macd(series([50.0] * 40))
    assert (m == 0).all() and (h == 0).all()


def test_crossovers_only_on_the_cross_day():
    macd_line = series([-1, -1, 1, 2, 2, -1, -2])
    signal = series([0] * 7)
    up, down = crossovers(macd_line, signal)
    assert up.tolist() == [False, False, True, False, False, False, False]
    assert down.tolist() == [True, False, False, False, False, True, False]


def test_wave_gives_one_trade_bought_low_sold_high():
    df, trades = run_macd(series(WAVE))
    assert len(trades) == 1 and trades[0]["status"] == "closed"
    assert 60 < df.index.get_loc(trades[0]["entry"]) < 90
    assert 120 < df.index.get_loc(trades[0]["exit"]) < 150
    assert trades[0]["return"] > 0.2


def test_no_signals_during_warm_up():
    # the falling start would give an early bearish "cross" on day 1
    df, _ = run_macd(series(WAVE))
    assert (df["held"].iloc[:35] == 0).all()


def test_trade_starts_the_day_after_the_signal():
    close = series([10, 10, 10, 12, 12, 9, 9])
    buy = close.index == close.index[2]
    sell = close.index == close.index[4]
    df, trades = backtest(close, pd.Series(buy, close.index),
                          pd.Series(sell, close.index))
    assert df["held"].tolist() == [0, 0, 0, 1, 1, 0, 0]
    assert math.isclose(trades[0]["return"], 12 / 10 - 1)


def test_open_trade_is_not_counted():
    close = series([10, 10, 11, 12])
    buy = pd.Series([False, True, False, False], close.index)
    df, trades = backtest(close, buy, pd.Series(False, close.index))
    assert trades[0]["status"] == "open"
    assert summarize(df, trades)["trades"] == 0


def test_summary_average_win_and_loss():
    # trade 1: buy at 10, sell at 12 (+20%); trade 2: buy at 12, sell at 9
    close = series([10, 10, 12, 12, 12, 9, 9])
    buy = pd.Series([0, 1, 0, 1, 0, 0, 0], close.index).astype(bool)
    sell = pd.Series([0, 0, 1, 0, 0, 1, 0], close.index).astype(bool)
    s = summarize(*backtest(close, buy, sell))
    assert s["trades"] == 2
    assert s["win_rate"] == 0.5
    assert math.isclose(s["avg_win"], 0.20)
    assert math.isclose(s["avg_loss"], -0.25)
    assert math.isclose(s["profit_factor"], 0.8)


def test_optimize_skips_fast_above_slow_and_sorts():
    grid = optimize(series(WAVE), fasts=[8, 30], slows=[20, 26],
                    signals=[5, 9])
    assert (grid["fast"] < grid["slow"]).all()
    assert len(grid) == 4
    assert grid["total_return"].is_monotonic_decreasing


def test_rsi2_still_works():
    df, trades = run_rsi2(series([100, 101, 100, 96, 100, 104, 105]))
    assert len(trades) == 1
    assert math.isclose(trades[0]["return"], 104 / 96 - 1)


def test_scan_skips_bad_tickers():
    fake = {"WAVE": series(WAVE)}

    def loader(t):
        if t not in fake:
            raise ValueError("no data")
        return fake[t]

    out = scan(["BAD", "WAVE"], params={"fast": (8, 20, 5)}, loader=loader,
               pause=0)
    assert out["ticker"].tolist() == ["WAVE"]
    assert {"macd_return", "fast_return", "rsi2_return"} <= set(out.columns)

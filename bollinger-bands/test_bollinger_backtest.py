"""Tests for bollinger_backtest.py on made-up prices (no internet needed).

Run:  python -m pytest test_bollinger_backtest.py -q
"""
import math

import numpy as np
import pandas as pd

from bollinger_backtest import (STRATEGIES, backtest, bollinger_bands,
                                breakout_signals, mean_reversion_signals,
                                rsi2_wide_band_signals, run, scan, squeeze,
                                squeeze_signals, summarize)


def series(prices):
    return pd.Series(prices, dtype=float,
                     index=pd.bdate_range("2024-01-01", periods=len(prices)))


def wiggle(n, center=100.0, size=1.0):
    """Small up-down zigzag so the bands have some width."""
    return [center + (size if i % 2 else -size) for i in range(n)]


def test_bands_match_rolling_mean_and_std():
    close = series(np.linspace(100, 130, 60) + np.sin(np.arange(60)))
    middle, upper, lower, width = bollinger_bands(close, 20, 2)
    std = close.rolling(20).std()
    assert np.allclose(middle.dropna(), close.rolling(20).mean().dropna())
    assert np.allclose((upper - middle).dropna(), (2 * std).dropna())
    assert np.allclose((middle - lower).dropna(), (2 * std).dropna())
    assert np.allclose(width.dropna(),
                       ((upper - lower) / middle).dropna())


def test_no_bands_before_20_days():
    middle, upper, lower, width = bollinger_bands(series(wiggle(30)))
    assert middle.iloc[:19].isna().all() and middle.iloc[19:].notna().all()


def test_mean_reversion_buys_the_drop_and_sells_at_the_middle():
    # calm, then a sharp drop below the lower band, then a recovery
    prices = wiggle(30) + [90, 91, 95, 99, 101, 102, 101, 102]
    close = series(prices)
    df, trades = run(close, "bb_mean_rev")
    assert len(trades) >= 1
    first = trades[0]
    assert first["entry"] == close.index[31]   # signal day 30, buy day 31
    assert first["return"] > 0


def test_breakout_buys_the_pop_and_sells_below_the_middle():
    prices = wiggle(30) + [110, 112, 115, 113, 100, 99, 99]
    close = series(prices)
    buy, sell = breakout_signals(close)
    assert buy.iloc[30]
    df, trades = run(close, "bb_breakout")
    assert trades[0]["entry"] == close.index[31]
    assert trades[0]["status"] == "closed"


def noise(n, size, seed):
    rng = np.random.default_rng(seed)
    return list(100 + rng.normal(0, size, n))


def test_squeeze_detects_narrow_bands():
    # noisy for 200 days, then very calm: width drops into its bottom 20%
    prices = noise(200, 3, seed=3) + noise(40, 0.1, seed=4)
    width = bollinger_bands(series(prices))[3]
    sq = squeeze(width)
    assert sq.iloc[:145].sum() == 0       # 20 + 125 days of warm-up
    assert sq.iloc[-1]


def test_squeeze_strategy_needs_a_recent_squeeze():
    # the same jump to 120, with and without a calm spell before it
    calm = noise(200, 3, seed=5) + noise(40, 0.1, seed=6) + [120]
    noisy = noise(240, 3, seed=5) + [120]
    assert squeeze_signals(series(calm))[0].iloc[-1]
    assert not squeeze_signals(series(noisy))[0].iloc[-1]
    # plain breakout fires on both
    assert breakout_signals(series(noisy))[0].iloc[-1]


def test_band_width_filter_only_removes_buys():
    rng = np.random.default_rng(0)
    close = series(100 * np.cumprod(1 + rng.normal(0, 0.01, 400)))
    plain_buy, plain_sell = STRATEGIES["rsi2"](close)
    buy, sell = rsi2_wide_band_signals(close)
    assert (buy <= plain_buy).all()   # never adds a buy
    assert buy.sum() < plain_buy.sum()
    assert sell.equals(plain_sell)


def test_trade_starts_the_day_after_the_signal():
    close = series([10, 10, 10, 12, 12, 9, 9])
    buy = pd.Series(close.index == close.index[2], close.index)
    sell = pd.Series(close.index == close.index[4], close.index)
    df, trades = backtest(close, buy, sell)
    assert df["held"].tolist() == [0, 0, 0, 1, 1, 0, 0]
    assert math.isclose(trades[0]["return"], 12 / 10 - 1)


def test_summary_counts_only_closed_trades():
    close = series([10, 10, 12, 12, 12, 9, 9, 10])
    buy = pd.Series([0, 1, 0, 1, 0, 0, 1, 0], close.index).astype(bool)
    sell = pd.Series([0, 0, 1, 0, 0, 1, 0, 0], close.index).astype(bool)
    s = summarize(*backtest(close, buy, sell))
    assert s["trades"] == 2          # the last trade is still open
    assert s["win_rate"] == 0.5
    assert math.isclose(s["profit_factor"], 0.20 / 0.25)


def test_every_strategy_runs():
    rng = np.random.default_rng(1)
    close = series(100 * np.cumprod(1 + rng.normal(0, 0.015, 300)))
    for name in STRATEGIES:
        s = summarize(*run(close, name))
        assert s["trades"] >= 0 and np.isfinite(s["total_return"])


def test_scan_skips_bad_tickers():
    rng = np.random.default_rng(2)
    good = series(100 * np.cumprod(1 + rng.normal(0, 0.015, 300)))

    def loader(t):
        if t != "GOOD":
            raise ValueError("no data")
        return good

    out = scan(["BAD", "GOOD"], loader=loader, pause=0)
    assert out["ticker"].tolist() == ["GOOD"]
    assert {"bb_mean_rev_return", "bb_squeeze_trades",
            "rsi2_bb_filter_pf"} <= set(out.columns)


def test_mean_reversion_signal_columns():
    close = series(wiggle(30) + [90])
    buy, sell = mean_reversion_signals(close)
    assert buy.iloc[-1] and not sell.iloc[-1]

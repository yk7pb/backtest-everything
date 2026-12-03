"""Tests for combine_strategies.py on made-up prices (no internet needed).

Run:  python -m pytest test_combine_strategies.py -q
"""
import math

import numpy as np
import pandas as pd

from combine_strategies import (ASSIGN, START, backtest, build, calculate_adx,
                                classify, portfolio, profit_factor, stats,
                                summary_table)


def ohlc_from(close, spread=0.5):
    close = pd.Series(close, dtype=float,
                      index=pd.bdate_range("2017-01-02", periods=len(close)))
    return pd.DataFrame({"High": close + spread, "Low": close - spread,
                         "Close": close})


def trending(n=500):
    """Steady climb with small same-direction steps."""
    return 100 * np.cumprod(np.full(n, 1.004)
                            + np.random.default_rng(0).normal(0, 0.001, n))


def choppy(n=500):
    """Bounces up and down around 100."""
    rng = np.random.default_rng(1)
    return 100 + np.array([(-1) ** i for i in range(n)]) \
        * rng.uniform(0.5, 1.5, n)


def test_adx_high_for_a_trend_low_for_chop():
    up = ohlc_from(trending())
    chop = ohlc_from(choppy())
    adx_up = calculate_adx(up["High"], up["Low"], up["Close"]).iloc[-1]
    adx_chop = calculate_adx(chop["High"], chop["Low"], chop["Close"]).iloc[-1]
    assert adx_up > 25 > adx_chop


def test_classify_trending_and_mean_reverting():
    assert classify(ohlc_from(choppy()))[0] == "mean_reverting"
    rng = np.random.default_rng(2)
    # momentum: each day's move partly repeats the day before's
    moves = [0.0]
    for e in rng.normal(0.002, 0.004, 499):
        moves.append(0.5 * moves[-1] + e)
    momentum = 100 * np.cumprod(1 + np.array(moves))
    label, adx, ac = classify(ohlc_from(momentum))
    assert ac > 0 and adx > 25 and label == "trending"


def test_assignment_map():
    assert ASSIGN == {"mean_reverting": "rsi2", "trending": "macd",
                      "neutral": "bb_mean_rev"}


def test_trade_starts_the_day_after_the_signal_and_open_trade_ignored():
    close = pd.Series([10, 10, 10, 12, 12, 9, 9, 10.0])
    buy = pd.Series([0, 0, 1, 0, 0, 0, 1, 0]).astype(bool)
    sell = pd.Series([0, 0, 0, 0, 1, 0, 0, 0]).astype(bool)
    daily, trades = backtest(close, buy, sell)
    assert len(trades) == 1 and math.isclose(trades[0], 0.2)
    assert math.isclose(daily.iloc[3], 0.2) and daily.iloc[5] == 0


def test_stats_and_profit_factor():
    total, dd = stats(pd.Series([0.1, -0.5, 0.0]))
    assert math.isclose(total, 1.1 * 0.5 - 1)
    assert math.isclose(dd, -0.5)
    assert math.isclose(profit_factor([0.2, -0.1, 0.1]), 3.0)
    assert np.isnan(profit_factor([0.1]))


def test_portfolio_is_the_equal_weight_average():
    frame = pd.DataFrame({"A": [0.02, 0.0], "B": [0.0, np.nan]})
    assert portfolio(frame).tolist() == [0.01, 0.0]


def test_build_classifies_on_earlier_years_only():
    # choppy before START, then a strong trend: must still be mean reverting
    before = list(choppy(521))
    after = list(100 * np.cumprod(np.full(300, 1.01)))
    data = ohlc_from(before + after)
    assert data.index[521] >= pd.Timestamp(START)

    def loader(t):
        if t == "NEW":
            return data[data.index >= START]   # no history before 2019
        if t == "BAD":
            raise ValueError("no data")
        return data

    results, frames = build(["OLD", "NEW", "BAD"], loader=loader, pause=0)
    assert results["ticker"].tolist() == ["OLD"]
    assert results.loc[0, "class"] == "mean_reverting"
    assert results.loc[0, "strategy"] == "rsi2"
    assert frames["combined"]["OLD"].equals(frames["rsi2"]["OLD"])
    table = summary_table(results, frames)
    assert table["approach"].tolist() == ["combined", "rsi2", "macd",
                                          "bb_mean_rev", "buy_hold"]
    bh = table.set_index("approach").loc["buy_hold", "portfolio_return"]
    assert math.isclose(bh, results.loc[0, "buy_hold_return"])

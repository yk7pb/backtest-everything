"""Tests for rsi2_backtest.py on made-up prices (no internet needed).

Run:  python -m pytest test_rsi2_backtest.py -q
"""
import math

import numpy as np
import pandas as pd

from rsi2_backtest import calculate_rsi, run_rsi_strategy, summarize


def series(prices):
    return pd.Series(prices, dtype=float,
                     index=pd.bdate_range("2024-01-01", periods=len(prices)))


def test_rsi_matches_hand_calculation():
    # changes: +2, -1 -> avg gain 1, avg loss 0.5, RS 2, RSI 66.67
    rsi = calculate_rsi(series([10, 12, 11]))
    assert math.isclose(rsi.iloc[-1], 100 - 100 / 3)
    assert rsi.iloc[:2].isna().all()


def test_rsi_extremes():
    assert calculate_rsi(series([10, 11, 12])).iloc[-1] == 100
    assert calculate_rsi(series([12, 11, 10])).iloc[-1] == 0
    assert calculate_rsi(series([10, 10, 10])).iloc[-1] == 50


# Day 3: two drops in a row -> RSI 0 -> buy at the close (96).
# Day 5: two rises in a row -> RSI 100 -> sell at the close (104).
PRICES = [100, 101, 100, 96, 100, 104, 105, 106]


def test_trade_starts_the_day_after_the_signal():
    df, trades = run_rsi_strategy(series(PRICES))
    assert df["signal"].iloc[3] == 1           # buy signal at day 3 close
    assert df["held"].iloc[3] == 0             # ...but no return that day
    assert df["held"].iloc[4] == 1
    assert len(trades) == 1 and trades[0]["status"] == "closed"
    # bought at 96, sold at 104
    assert math.isclose(trades[0]["return"], 104 / 96 - 1)
    assert math.isclose(df["equity"].iloc[-1], 104 / 96)


def test_no_lookahead_a_one_day_crash_is_not_avoided():
    # the strategy can only react after the close, so the day-4 drop is taken
    df, trades = run_rsi_strategy(series([100, 101, 100, 96, 90, 95, 99]))
    assert df["held"].iloc[4] == 1
    assert df["strategy_return"].iloc[4] < 0


def test_open_trade_is_not_counted_in_win_rate():
    df, trades = run_rsi_strategy(series([100, 101, 100, 96, 95]))
    assert trades[-1]["status"] == "open"
    s = summarize(df, trades)
    assert s["trades"] == 0 and s["open_trades"] == 1
    assert np.isnan(s["win_rate"])


def test_costs_reduce_the_trade_return():
    _, free = run_rsi_strategy(series(PRICES))
    _, paid = run_rsi_strategy(series(PRICES), cost=0.001)
    assert math.isclose(paid[0]["return"],
                        (1 + free[0]["return"]) * (1 - 0.001) ** 2 - 1,
                        abs_tol=5e-4)
    assert paid[0]["return"] < free[0]["return"]


def test_summary_metrics():
    # one win (96 -> 104), then one loss (98 -> 94)
    prices = PRICES + [100, 98, 90, 92, 94]
    df, trades = run_rsi_strategy(series(prices))
    s = summarize(df, trades)
    assert s["trades"] == 2
    assert s["win_rate"] == 0.5
    returns = [t["return"] for t in trades]
    assert math.isclose(s["profit_factor"], returns[0] / -returns[1])
    assert s["max_drawdown"] < 0
    assert math.isclose(s["buy_hold_return"], 94 / 100 - 1)
    assert math.isclose(returns[1], 94 / 98 - 1)

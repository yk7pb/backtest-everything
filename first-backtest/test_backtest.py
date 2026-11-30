"""Tests for backtest.py on made-up prices (no internet needed).

Run:  python -m pytest test_backtest.py -q
"""
import math

import pandas as pd

from backtest import backtest, rsi_signal, sma_crossover_signal


def make(prices):
    idx = pd.bdate_range("2024-01-01", periods=len(prices))
    return pd.DataFrame({"Close": [float(p) for p in prices]}, index=idx)


def test_crossover_signal():
    # falling then rising: the fast average crosses above the slow one
    data = make([10, 9, 8, 7, 8, 9, 10, 11])
    sig = sma_crossover_signal(data.copy(), fast=2, slow=4)
    assert list(sig[:5]) == [0, 0, 0, 0, 0]
    assert sig.iloc[5] == 1  # SMA2 8.5 > SMA4 8.0


def test_signal_is_traded_the_next_day():
    data = make([10, 9, 8, 7, 8, 9, 10, 11])
    r = backtest(data, fast=2, slow=4)
    d = r["data"]
    assert d["signal"].iloc[5] == 1 and d["position"].iloc[5] == 0
    # in the market from day 6: bought at 9, still holding at 11
    assert math.isclose(r["strategy_return"], 11 / 9 - 1)
    assert r["open_trade"] == 1 and r["trades"] == 0


def test_returns_compound():
    data = make([100, 110, 99])  # +10% then -10%
    r = backtest(data, lambda d: pd.Series(1, index=d.index))
    assert math.isclose(r["buy_hold_return"], 99 / 100 - 1)
    assert math.isclose(r["strategy_return"], 99 / 100 - 1)  # day 0 not held


def test_win_rate_counts_trades_not_days():
    # trade 1: 100 -> 110 (a win, with a down day inside)
    # trade 2: 110 -> 100 (a loss)
    prices = [100, 100, 105, 103, 110, 110, 110, 105, 100, 100]
    sig = [1, 1, 1, 1, 0, 1, 1, 1, 0, 0]
    data = make(prices)
    r = backtest(data, lambda d: pd.Series(sig, index=d.index))
    assert r["trades"] == 2
    assert r["win_rate"] == 0.5
    t1, t2 = (t["return"] for t in r["trade_list"])
    assert math.isclose(t1, 110 / 100 - 1)
    assert math.isclose(t2, 100 / 110 - 1)
    assert math.isclose(r["profit_factor"], t1 / abs(t2))
    assert r["max_drawdown"] < 0


def test_rsi_signal_holds_until_overbought():
    data = make([100, 101, 100, 96, 100, 104, 105])
    sig = rsi_signal(data.copy())
    assert list(sig) == [0, 0, 0, 1, 1, 0, 0]

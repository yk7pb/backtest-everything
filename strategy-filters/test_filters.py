"""Tests for filters.py on made-up prices (no internet needed).

Run:  python -m pytest test_filters.py -q
"""
import numpy as np
import pandas as pd

from filters import (backtest, compare, day_filter, random_day_filter,
                     trend_filter,
                     vix_filter, volume_filter)


def ohlcv(closes, volume=None):
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    vol = np.full(len(closes), 1_000_000.0) if volume is None else volume
    return pd.DataFrame({"Close": closes, "Volume": vol}, index=idx)


# Day 3 (Thu Jan 4): two drops -> RSI 0 -> buy signal at the close.
# Day 5: two rises -> RSI 100 -> sell. Day 9 (Fri): buy again, day 11: sell.
PRICES = [100, 101, 100, 96, 100, 104, 105, 106, 103, 99, 103, 108, 109]


def test_baseline_two_winning_trades():
    r = backtest(ohlcv(PRICES))
    assert r["trades"] == 2
    assert r["win_rate"] == 1.0


def test_blocking_everything_means_no_trades():
    data = ohlcv(PRICES)
    r = backtest(data, pd.Series(False, index=data.index))
    assert r["trades"] == 0 and r["total_return"] == 0


def test_filter_blocks_entries_not_exits():
    data = ohlcv(PRICES)
    # allow only the first signal day: one trade, and it still exits
    allow = pd.Series(False, index=data.index)
    allow.iloc[3] = True
    r = backtest(data, allow)
    assert r["trades"] == 1
    assert np.isclose(r["total_return"], 104 / 96 - 1)


def test_day_filter_uses_the_signal_day():
    data = ohlcv(PRICES)
    thursday = data.index[3]
    assert thursday.dayofweek == 3
    assert backtest(data, day_filter(data.index, [3]))["trades"] == 1
    assert backtest(data, day_filter(data.index, [4]))["trades"] == 1  # day 9
    assert backtest(data, day_filter(data.index, [0]))["trades"] == 0


def test_vix_filter_bands_and_missing_days():
    idx = pd.bdate_range("2024-01-01", periods=4)
    vix = pd.Series([12.0, 18.0, 31.0], index=idx[[0, 1, 3]])  # day 2 missing
    assert vix_filter(vix, idx, high=15).tolist() == [True, False, False, False]
    # missing day 2 carries day 1's 18 forward
    assert vix_filter(vix, idx, 15, 25).tolist() == [False, True, True, False]
    assert vix_filter(vix, idx, low=30).tolist() == [False, False, False, True]


def test_trend_filter_false_during_warm_up():
    close = pd.Series(np.linspace(100, 130, 60))
    ok = trend_filter(close, 50)
    assert not ok.iloc[:49].any()
    assert ok.iloc[-1]


def test_volume_filter():
    vol = pd.Series([100.0] * 25)
    vol.iloc[-1] = 300
    ok = volume_filter(vol, 2.0)
    assert ok.iloc[-1] and not ok.iloc[-2]


def test_compare_flags_too_few_trades():
    data = ohlcv(PRICES)
    tests = {"base": None, "thursday": day_filter(data.index, [3])}
    df = compare(data, tests, min_trades=2)
    assert df.loc["base", "verdict"] == "BASELINE"
    assert df.loc["thursday", "verdict"] == "TOO FEW TRADES"


def test_random_day_filter_is_repeatable():
    idx = pd.bdate_range("2024-01-01", periods=1000)
    a = random_day_filter(idx, 0.2, seed=1)
    assert a.equals(random_day_filter(idx, 0.2, seed=1))
    assert 0.15 < a.mean() < 0.25

"""Tests for scanner.py on made-up prices (no internet needed).

Run:  python -m pytest test_scanner.py -q
"""
import numpy as np
import pandas as pd

from scanner import (calculate_rsi, check_golden_cross, check_macd_cross,
                     check_rsi2, check_volume_spike, crossed_above,
                     days_oversold, scan, signal_strength)


def ohlcv(closes, volume=None):
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    vol = np.full(len(closes), 1_000_000.0) if volume is None else volume
    return pd.DataFrame({"Close": closes, "Volume": vol}, index=idx)


def test_days_oversold_counts_the_current_streak():
    rsi = pd.Series([5, 50, 4, 3, 2.5])
    assert days_oversold(rsi) == 3
    assert days_oversold(pd.Series([5, 50])) == 0


def test_signal_strength_scale():
    assert signal_strength(0, 5, "UP") == 100
    assert signal_strength(10, 0, "DOWN") == 0
    assert signal_strength(5, 1, "UP") == 25 + 6 + 20


def test_rsi2_flags_an_uptrend_dip():
    # 60 days rising, then two sharp drops: RSI ~9 then 0, still above SMA 50
    closes = list(np.linspace(100, 160, 60)) + [150, 140]
    row = check_rsi2(ohlcv(closes))
    assert row["RSI"] == 0
    assert row["DaysOversold"] == 2
    assert row["Trend"] == "UP"
    assert row["Strength"] == signal_strength(0, 2, "UP")


def test_rsi2_ignores_a_rising_stock():
    assert check_rsi2(ohlcv(np.linspace(100, 120, 30))) is None


def test_rsi2_trend_unknown_without_50_days():
    row = check_rsi2(ohlcv([100, 101, 102, 100, 98]))
    assert row["Trend"] == "?"


def test_crossed_above_only_on_the_cross_day():
    slow = pd.Series([5.0, 5, 5, 5])
    assert crossed_above(pd.Series([4.0, 4, 4, 6]), slow)
    assert not crossed_above(pd.Series([4.0, 4, 6, 7]), slow)  # yesterday
    assert not crossed_above(pd.Series([4.0, 4, 4, 4]), slow)


def first_true_day(data, check):
    """Index of the first day `check` fires when run on data up to that day."""
    for i in range(2, len(data) + 1):
        if check(data.iloc[:i]) is not None:
            return i
    return None


def test_golden_cross_fires_once():
    closes = list(np.linspace(200, 100, 250)) + list(np.linspace(100, 220, 150))
    data = ohlcv(closes)
    day = first_true_day(data, check_golden_cross)
    assert day is not None
    assert check_golden_cross(data.iloc[:day + 1]) is None  # not the day after


def test_macd_cross_after_a_turn():
    closes = list(np.linspace(150, 100, 60)) + list(np.linspace(100, 120, 20))
    data = ohlcv(closes)
    day = first_true_day(data, check_macd_cross)
    assert day is not None and day > 60


def test_volume_spike():
    vol = np.full(30, 1_000_000.0)
    vol[-1] = 3_500_000
    assert check_volume_spike(ohlcv(np.full(30, 50.0), vol))["VolumeX"] == 3.5
    vol[-1] = 2_000_000
    assert check_volume_spike(ohlcv(np.full(30, 50.0), vol)) is None


def test_scan_skips_bad_tickers_and_sorts_by_strength():
    up_dip = ohlcv(list(np.linspace(100, 160, 60)) + [150, 140])
    down = ohlcv(list(np.linspace(160, 100, 60)) + [99, 98])
    flat_up = ohlcv(np.linspace(100, 120, 62))
    fake = {"UPDIP": up_dip, "DOWN": down, "RISING": flat_up}

    def loader(ticker):
        if ticker == "BAD":
            raise ValueError("no data")
        return fake[ticker]

    result = scan(["DOWN", "BAD", "UPDIP", "RISING"], loader=loader,
                  sectors={"UPDIP": "Tech"}, pause=0)
    assert result["Ticker"].tolist() == ["UPDIP", "DOWN"]
    assert result.loc[0, "Sector"] == "Tech"
    assert result.loc[1, "Trend"] == "DOWN"

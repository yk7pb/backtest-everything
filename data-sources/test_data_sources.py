"""Tests for data_sources.py with sample responses (no internet, no keys).

Run:  python -m pytest test_data_sources.py -q
"""
import pandas as pd
import pytest

from data_sources import (add_vix_filter, dolthub_to_backtest_format,
                          parse_alpha_vantage, parse_theta_response,
                          survivorship_warning)


def test_alpha_vantage_parsing():
    payload = {"Meta Data": {}, "Time Series (Daily)": {
        "2024-01-03": {"1. open": "2", "2. high": "3", "3. low": "1",
                       "4. close": "2.5", "5. volume": "100"},
        "2024-01-02": {"1. open": "1", "2. high": "2", "3. low": "0.5",
                       "4. close": "1.5", "5. volume": "50"}}}
    df = parse_alpha_vantage(payload)
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert df.index[0] == pd.Timestamp("2024-01-02")  # sorted oldest first
    assert df["Close"].iloc[-1] == 2.5


def test_alpha_vantage_rate_limit_is_an_error():
    with pytest.raises(RuntimeError, match="rate limit"):
        parse_alpha_vantage({"Information": "API rate limit reached"})


def test_vix_filter_uses_previous_day():
    idx = pd.bdate_range("2024-01-01", periods=4)
    prices = pd.DataFrame({"Close": [1, 2, 3, 4]}, index=idx)
    vix = pd.Series([12, 20, 30, 14], index=idx)
    out = add_vix_filter(prices, vix)
    assert pd.isna(out["vix"].iloc[0])
    assert list(out["vix_regime"].iloc[1:]) == ["low", "medium", "high"]


def test_dolthub_rows_match_tutorial_4_format():
    raw = pd.DataFrame({
        "date": ["2024-01-02"], "act_symbol": ["SPY"],
        "expiration": ["2024-02-02"], "strike": [450.0], "call_put": ["Put"],
        "bid": [1.0], "ask": [1.2], "vol": [0.15], "delta": [-0.1],
        "gamma": [0.01], "theta": [-0.05], "vega": [0.2]})
    df = dolthub_to_backtest_format(raw)
    for col in ["date", "expiration", "strike", "option_type", "bid", "ask",
                "delta"]:  # what options_backtest.py requires
        assert col in df.columns
    assert df["option_type"].iloc[0] == "put"
    assert df["mid"].iloc[0] == pytest.approx(1.1)
    assert df["date"].iloc[0] == pd.Timestamp("2024-01-02")


def test_theta_response_parsing():
    payload = {"header": {"format": ["ms_of_day", "close", "date"]},
               "response": [[57600000, 1.25, 20240102],
                            [57600000, 1.40, 20240103]]}
    df = parse_theta_response(payload)
    assert df["date"].iloc[1] == pd.Timestamp("2024-01-03")
    assert df["close"].tolist() == [1.25, 1.40]


def test_survivorship_warning():
    w = survivorship_warning(["AAPL", "TSLA", "NVDA"],
                             ["AAPL", "NVDA", "XYZ"])
    assert w == {"added_later": ["TSLA"], "dropped_since": ["XYZ"]}

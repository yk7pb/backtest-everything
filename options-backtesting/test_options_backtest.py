"""Tests for options_backtest.py on a small synthetic options chain.

Run:  python -m pytest test_options_backtest.py -q
"""
import math

import numpy as np
import pandas as pd

from options_backtest import (backtest_credit_spread, backtest_iron_condor,
                              calculate_metrics)

ENTRY = pd.Timestamp("2024-01-02")
EXPIRATION = pd.Timestamp("2024-01-31")
DELTAS = {"put": {85: -0.05, 90: -0.10, 95: -0.25, 100: -0.50},
          "call": {100: 0.50, 105: 0.25, 110: 0.10, 115: 0.05}}


def make_chain(prices, sides=("put", "call"), with_underlying=True):
    """One expiration, one row per strike per day.

    prices: {date_string: underlying close}. Mid = intrinsic + time value that
    shrinks with distance from the money and with days left.
    """
    rows = []
    for d, s in prices.items():
        date = pd.Timestamp(d)
        days_left = (EXPIRATION - date).days
        for side in sides:
            for strike, delta in DELTAS[side].items():
                intrinsic = max(strike - s, 0) if side == "put" else max(s - strike, 0)
                time_value = 2.0 * math.exp(-abs(strike - s) / 10) * days_left / 29
                mid = intrinsic + time_value
                row = {"date": date, "expiration": EXPIRATION, "strike": strike,
                       "option_type": side, "bid": mid - 0.02, "ask": mid + 0.02,
                       "mid": mid, "delta": delta}
                if with_underlying:
                    row["underlying_price"] = s
                rows.append(row)
    return pd.DataFrame(rows)


CRASH = {"2024-01-02": 100, "2024-01-10": 95, "2024-01-20": 88, "2024-01-31": 80}
FLAT = {"2024-01-02": 100, "2024-01-10": 100, "2024-01-20": 100, "2024-01-31": 100}


def one_trade(fn, data, **kw):
    kw.setdefault("target_delta", 0.10)
    kw.setdefault("target_dte", 30)
    kw.setdefault("spread_width", 5)
    kw.setdefault("stop_loss", None)
    trades = fn(data, trade_interval=1000, **kw)  # only the first day trades
    assert len(trades) == 1
    return trades.iloc[0]


def test_put_spread_expiring_itm_is_a_max_loss():
    t = one_trade(backtest_credit_spread, make_chain(CRASH), side="put",
                  profit_target=0.50)
    assert t["exit"] == "expiration"
    # SPY at 80 is below both strikes (90/85): the spread is worth the full $5
    assert math.isclose(t["pnl"], (t["credit"] - 5) * 100)
    assert t["pnl"] < 0


def test_iron_condor_expiring_itm_loses_and_metrics_show_it():
    trades = backtest_iron_condor(make_chain(CRASH), target_delta=0.10,
                                  target_dte=30, spread_width=5,
                                  profit_target=0.50, trade_interval=1000)
    m = calculate_metrics(trades)
    assert m["win_rate"] == 0
    assert m["total_pnl"] < 0
    assert m["profit_factor"] == 0


def test_otm_at_expiry_keeps_full_credit():
    t = one_trade(backtest_iron_condor, make_chain(FLAT), profit_target=None)
    assert t["exit"] == "expiration"
    assert math.isclose(t["pnl"], t["credit"] * 100)


def test_partial_itm_settles_at_intrinsic():
    prices = dict(CRASH, **{"2024-01-31": 88})  # between 90 and 85
    t = one_trade(backtest_credit_spread, make_chain(prices), side="put",
                  profit_target=0.50)
    assert math.isclose(t["pnl"], (t["credit"] - 2) * 100)


def test_without_underlying_uses_last_quote_not_full_credit():
    t = one_trade(backtest_credit_spread,
                  make_chain(CRASH, with_underlying=False), side="put",
                  profit_target=0.50)
    assert t["exit"] == "expiration_last_quote"
    assert t["pnl"] < 0


def test_trade_still_open_when_data_ends_is_not_counted():
    early = {k: v for k, v in CRASH.items() if k < "2024-01-31"}
    trades = backtest_credit_spread(make_chain(early), side="put",
                                    target_delta=0.10, target_dte=30,
                                    spread_width=5, profit_target=0.50,
                                    trade_interval=1000)
    assert trades.iloc[0]["exit"] == "open"
    assert np.isnan(trades.iloc[0]["pnl"])
    m = calculate_metrics(trades)
    assert m["total_trades"] == 0 and m["open_trades"] == 1


def test_credit_spread_missing_side_does_not_crash():
    puts_only = make_chain(FLAT, sides=("put",))
    trades = backtest_credit_spread(puts_only, side="call", target_delta=0.10,
                                    target_dte=30, spread_width=5,
                                    profit_target=0.50)
    assert trades.empty


def test_profit_target_still_exits_early():
    t = one_trade(backtest_iron_condor, make_chain(FLAT), profit_target=0.50)
    assert t["exit"] == "profit_target"
    assert t["pnl"] > 0

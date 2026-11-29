"""
Options Backtesting in Python — Starter Code
Backtest Everything (https://youtube.com/@BacktestEverything)

Iron condors, credit spreads, and any multi-leg options strategy.
Companion code for: "How to Backtest Options in Python (Full Code)"
https://youtu.be/SoNuHVa7wL4
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ── DATA LOADING ─────────────────────────────────────────────────────────────

def load_options_data(filepath):
    """Load options chain data from CSV.

    Expected columns: date, expiration, strike, option_type, bid, ask,
                      delta, gamma, theta, vega, iv, open_interest
    Optional column:  underlying_price (stock/ETF close on that date).
                      Strongly recommended: trades held to expiration are then
                      settled at intrinsic value instead of the last quote.
    """
    df = pd.read_csv(filepath, parse_dates=["date", "expiration"])
    df["mid"] = (df["bid"] + df["ask"]) / 2
    return df


# ── STRIKE SELECTION ─────────────────────────────────────────────────────────

def find_strike_by_delta(chain, option_type, target_delta):
    """Find the strike closest to a target delta.

    Parameters
    ----------
    chain : DataFrame — single-day, single-expiration options chain
    option_type : str — 'call' or 'put'
    target_delta : float — e.g. 0.10 for 10 delta (always positive)
    """
    subset = chain[chain["option_type"] == option_type].copy()
    if subset.empty:
        return None
    subset["delta_abs"] = subset["delta"].abs()
    subset["delta_diff"] = (subset["delta_abs"] - target_delta).abs()
    return subset.loc[subset["delta_diff"].idxmin()]


def find_expiration_by_dte(chain, trade_date, target_dte):
    """Find the expiration closest to target DTE."""
    expirations = chain["expiration"].unique()
    dtes = pd.Series(expirations) - trade_date
    dtes_days = dtes.dt.days
    idx = (dtes_days - target_dte).abs().idxmin()
    return expirations[idx]


# ── IRON CONDOR BACKTEST ─────────────────────────────────────────────────────

def backtest_iron_condor(data, target_delta=0.10, target_dte=30,
                         spread_width=5, profit_target=0.50,
                         stop_loss=None, trade_interval=1):
    """Backtest iron condors on historical options data.

    Parameters
    ----------
    data : DataFrame — full options dataset
    target_delta : float — delta for short strikes (e.g. 0.10)
    target_dte : int — days to expiration at entry
    spread_width : float — distance between short and long strikes
    profit_target : float — close at this % of credit (e.g. 0.50 = 50%)
    stop_loss : float or None — close at this multiple of credit (e.g. 2.0 = 200%)
    trade_interval : int — days between new trades (1 = daily)
    """
    trades = []
    trade_dates = sorted(data["date"].unique())

    i = 0
    while i < len(trade_dates):
        entry_date = trade_dates[i]
        day_chain = data[data["date"] == entry_date]

        if len(day_chain) == 0:
            i += trade_interval
            continue

        # find expiration
        expiration = find_expiration_by_dte(day_chain, entry_date, target_dte)
        exp_chain = day_chain[day_chain["expiration"] == expiration]

        if len(exp_chain) < 4:
            i += trade_interval
            continue

        # find short strikes by delta
        short_put = find_strike_by_delta(exp_chain, "put", target_delta)
        short_call = find_strike_by_delta(exp_chain, "call", target_delta)
        if short_put is None or short_call is None:
            i += trade_interval
            continue

        # long strikes = short strike +/- spread width
        long_put_strike = short_put["strike"] - spread_width
        long_call_strike = short_call["strike"] + spread_width

        long_put_row = exp_chain[
            (exp_chain["option_type"] == "put") &
            (exp_chain["strike"] == long_put_strike)
        ]
        long_call_row = exp_chain[
            (exp_chain["option_type"] == "call") &
            (exp_chain["strike"] == long_call_strike)
        ]

        if long_put_row.empty or long_call_row.empty:
            i += trade_interval
            continue

        long_put = long_put_row.iloc[0]
        long_call = long_call_row.iloc[0]

        # credit received
        credit = (short_put["mid"] + short_call["mid"]
                  - long_put["mid"] - long_call["mid"])

        if credit <= 0:
            i += trade_interval
            continue

        max_loss = spread_width - credit

        # track daily P&L until exit
        trade_result = track_trade(
            data, entry_date, expiration,
            short_put["strike"], long_put["strike"],
            short_call["strike"], long_call["strike"],
            credit, profit_target, stop_loss
        )

        trade_result["entry_date"] = entry_date
        trade_result["expiration"] = expiration
        trade_result["credit"] = credit
        trade_result["max_loss"] = max_loss
        trade_result["short_put_strike"] = short_put["strike"]
        trade_result["short_call_strike"] = short_call["strike"]
        trades.append(trade_result)

        i += trade_interval

    return pd.DataFrame(trades)


# ── CREDIT SPREAD BACKTEST ───────────────────────────────────────────────────

def backtest_credit_spread(data, side="put", target_delta=0.10,
                           target_dte=30, spread_width=5,
                           profit_target=0.50, stop_loss=None,
                           trade_interval=1):
    """Backtest put or call credit spreads.

    A credit spread is half an iron condor — same logic, two legs instead of four.
    """
    trades = []
    trade_dates = sorted(data["date"].unique())

    i = 0
    while i < len(trade_dates):
        entry_date = trade_dates[i]
        day_chain = data[data["date"] == entry_date]

        if len(day_chain) == 0:
            i += trade_interval
            continue

        expiration = find_expiration_by_dte(day_chain, entry_date, target_dte)
        exp_chain = day_chain[day_chain["expiration"] == expiration]

        short_strike_row = find_strike_by_delta(exp_chain, side, target_delta)
        if short_strike_row is None:  # no quotes for this side today
            i += trade_interval
            continue
        short_strike = short_strike_row["strike"]

        if side == "put":
            long_strike = short_strike - spread_width
        else:
            long_strike = short_strike + spread_width

        long_row = exp_chain[
            (exp_chain["option_type"] == side) &
            (exp_chain["strike"] == long_strike)
        ]

        if long_row.empty:
            i += trade_interval
            continue

        long_strike_row = long_row.iloc[0]
        credit = short_strike_row["mid"] - long_strike_row["mid"]

        if credit <= 0:
            i += trade_interval
            continue

        max_loss = spread_width - credit

        # track daily P&L (use None for the missing side)
        if side == "put":
            trade_result = track_trade(
                data, entry_date, expiration,
                short_strike, long_strike, None, None,
                credit, profit_target, stop_loss
            )
        else:
            trade_result = track_trade(
                data, entry_date, expiration,
                None, None, short_strike, long_strike,
                credit, profit_target, stop_loss
            )

        trade_result["entry_date"] = entry_date
        trade_result["expiration"] = expiration
        trade_result["credit"] = credit
        trade_result["max_loss"] = max_loss
        trade_result["side"] = side
        trades.append(trade_result)

        i += trade_interval

    return pd.DataFrame(trades)


# ── DAILY P&L TRACKING ───────────────────────────────────────────────────────

def underlying_at(data, day):
    """Underlying close on the last date on or before `day` (None if unknown)."""
    if "underlying_price" not in data.columns:
        return None
    rows = data[(data["date"] <= day) & data["underlying_price"].notna()]
    if rows.empty:
        return None
    last_date = rows["date"].max()
    return float(rows[rows["date"] == last_date]["underlying_price"].iloc[0])


def spread_value_at_expiry(price, short_put_strike, long_put_strike,
                           short_call_strike, long_call_strike):
    """Cost to close the position at expiration = intrinsic value of the legs."""
    cost = 0.0
    if short_put_strike is not None:
        cost += (max(short_put_strike - price, 0.0)
                 - max(long_put_strike - price, 0.0))
    if short_call_strike is not None:
        cost += (max(price - short_call_strike, 0.0)
                 - max(price - long_call_strike, 0.0))
    return cost


def track_trade(data, entry_date, expiration,
                short_put_strike, long_put_strike,
                short_call_strike, long_call_strike,
                credit, profit_target, stop_loss):
    """Track a trade day-by-day from entry to exit.

    Checks profit target and stop loss each day. A trade still open at
    expiration is settled at intrinsic value from the underlying price
    (or, without an underlying_price column, at the last quoted mid).
    Returns dict with pnl, exit, exit_date, days_held, missing_quote_days.
    pnl is NaN when the trade can't be closed (data ends before expiration).
    """
    trade_dates = sorted(data[
        (data["date"] >= entry_date) &
        (data["date"] <= expiration)
    ]["date"].unique())

    last_close_cost = None
    missing_quote_days = 0

    for day in trade_dates[1:]:  # skip entry day
        day_chain = data[
            (data["date"] == day) &
            (data["expiration"] == expiration)
        ]

        # current cost to close (None = a leg has no quote today)
        close_cost = 0.0

        if short_put_strike is not None:
            sp = day_chain[(day_chain["strike"] == short_put_strike) &
                           (day_chain["option_type"] == "put")]
            lp = day_chain[(day_chain["strike"] == long_put_strike) &
                           (day_chain["option_type"] == "put")]
            if sp.empty or lp.empty:
                close_cost = None
            else:
                close_cost += sp.iloc[0]["mid"] - lp.iloc[0]["mid"]

        if close_cost is not None and short_call_strike is not None:
            sc = day_chain[(day_chain["strike"] == short_call_strike) &
                           (day_chain["option_type"] == "call")]
            lc = day_chain[(day_chain["strike"] == long_call_strike) &
                           (day_chain["option_type"] == "call")]
            if sc.empty or lc.empty:
                close_cost = None
            else:
                close_cost += sc.iloc[0]["mid"] - lc.iloc[0]["mid"]

        if close_cost is None:
            missing_quote_days += 1
            continue

        last_close_cost = close_cost
        pnl = (credit - close_cost) * 100  # per contract
        days_held = (day - entry_date).days

        # profit target
        if profit_target and close_cost <= credit * (1 - profit_target):
            return {"pnl": pnl, "exit": "profit_target", "exit_date": day,
                    "days_held": days_held,
                    "missing_quote_days": missing_quote_days}

        # stop loss
        if stop_loss and close_cost >= credit * (1 + stop_loss):
            return {"pnl": pnl, "exit": "stop_loss", "exit_date": day,
                    "days_held": days_held,
                    "missing_quote_days": missing_quote_days}

    # data ends before expiration: the trade is still open, don't guess
    if data["date"].max() < expiration:
        return {"pnl": np.nan, "exit": "open", "exit_date": pd.NaT,
                "days_held": np.nan, "missing_quote_days": missing_quote_days}

    days_held = (expiration - entry_date).days

    # held to expiration: settle at intrinsic value (can be a max loss)
    price = underlying_at(data, expiration)
    if price is not None:
        close_cost = spread_value_at_expiry(
            price, short_put_strike, long_put_strike,
            short_call_strike, long_call_strike)
        exit_reason = "expiration"
    elif last_close_cost is not None:
        close_cost = last_close_cost  # no underlying: use the last quote
        exit_reason = "expiration_last_quote"
    else:
        return {"pnl": np.nan, "exit": "no_quotes", "exit_date": pd.NaT,
                "days_held": np.nan, "missing_quote_days": missing_quote_days}

    final_pnl = (credit - close_cost) * 100
    return {"pnl": final_pnl, "exit": exit_reason, "exit_date": expiration,
            "days_held": days_held, "missing_quote_days": missing_quote_days}


# ── METRICS ──────────────────────────────────────────────────────────────────

def calculate_metrics(trades_df):
    """Calculate options-specific backtest metrics.

    Returns dict with total_pnl, win_rate, profit_factor, avg_winner,
    avg_loser, max_drawdown, expected_value, total_trades.
    """
    closed = trades_df.dropna(subset=["pnl"]).sort_values("exit_date")
    pnl = closed["pnl"].reset_index(drop=True)
    winners = pnl[pnl > 0]
    losers = pnl[pnl < 0]

    total_trades = len(pnl)
    win_rate = len(winners) / total_trades if total_trades > 0 else 0

    avg_winner = winners.mean() if len(winners) > 0 else 0
    avg_loser = losers.mean() if len(losers) > 0 else 0

    profit_factor = (winners.sum() / abs(losers.sum())
                     if len(losers) > 0 and losers.sum() != 0 else float("inf"))

    expected_value = (win_rate * avg_winner +
                      (1 - win_rate) * avg_loser)

    # max drawdown, in the order trades were closed
    cumulative = pnl.cumsum()
    running_max = cumulative.cummax()
    drawdown = cumulative - running_max
    max_drawdown = drawdown.min() if total_trades > 0 else 0

    return {
        "total_pnl": pnl.sum(),
        "total_trades": total_trades,
        "win_rate": win_rate,
        "avg_winner": avg_winner,
        "avg_loser": avg_loser,
        "profit_factor": profit_factor,
        "expected_value": expected_value,
        "max_drawdown": max_drawdown,
        "avg_days_held": closed["days_held"].mean(),
        "open_trades": len(trades_df) - total_trades,
        "missing_quote_days": int(trades_df["missing_quote_days"].sum()),
        "exits": closed["exit"].value_counts().to_dict(),
    }


def print_metrics(metrics):
    """Print backtest results."""
    print(f"\n{'='*50}")
    print(f"  BACKTEST RESULTS")
    print(f"{'='*50}")
    print(f"  Total P&L:       ${metrics['total_pnl']:,.0f}")
    print(f"  Total Trades:    {metrics['total_trades']}")
    print(f"  Win Rate:        {metrics['win_rate']:.1%}")
    print(f"  Avg Winner:      ${metrics['avg_winner']:,.0f}")
    print(f"  Avg Loser:       ${metrics['avg_loser']:,.0f}")
    print(f"  Profit Factor:   {metrics['profit_factor']:.2f}")
    print(f"  Expected Value:  ${metrics['expected_value']:,.0f}")
    print(f"  Max Drawdown:    ${metrics['max_drawdown']:,.0f}")
    print(f"  Avg Days Held:   {metrics['avg_days_held']:.1f}")
    print(f"  Exits:           {metrics['exits']}")
    if metrics["open_trades"]:
        print(f"  Not counted:     {metrics['open_trades']} trades still open "
              f"or never quoted")
    if metrics["missing_quote_days"]:
        print(f"  Missing quotes:  {metrics['missing_quote_days']} trade-days "
              f"skipped (a leg had no quote)")
    print(f"{'='*50}\n")


# ── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # load data
    data = load_options_data("data/spy_options_sample.csv")
    if "underlying_price" not in data.columns:
        print("WARNING: no underlying_price column. Trades held to expiration "
              "are settled at their last quoted price, which can understate "
              "losses. Add the underlying close for accurate results.")
    print(f"Loaded {len(data):,} rows | "
          f"{data['date'].nunique()} trading days | "
          f"{data['date'].min().date()} to {data['date'].max().date()}")

    # iron condor: 10 delta, 30 DTE, $5 wide, 50% profit target
    print("\n--- Iron Condor ---")
    ic_trades = backtest_iron_condor(
        data,
        target_delta=0.10,
        target_dte=30,
        spread_width=5,
        profit_target=0.50,
        stop_loss=None,
    )
    if len(ic_trades) > 0:
        print_metrics(calculate_metrics(ic_trades))
    else:
        print("No trades generated. Check your data.")

    # put credit spread: 10 delta, 30 DTE, $5 wide, 50% profit target
    print("\n--- Put Credit Spread ---")
    pcs_trades = backtest_credit_spread(
        data,
        side="put",
        target_delta=0.10,
        target_dte=30,
        spread_width=5,
        profit_target=0.50,
        stop_loss=None,
    )
    if len(pcs_trades) > 0:
        print_metrics(calculate_metrics(pcs_trades))
    else:
        print("No trades generated. Check your data.")

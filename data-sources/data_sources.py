"""Five data sources for backtesting, one function each.

From the Backtest Everything tutorial "5 Free Data Sources for Backtesting".

    yfinance       daily stock/ETF prices          free, no key
    Alpha Vantage  stocks, forex, crypto            free key (25 calls/day)
    FRED           VIX, rates, inflation, macro     free key
    DoltHub        end-of-day options chains        free (install dolt)
    ThetaData      intraday + EOD options           paid (Theta Terminal)

API keys are read from environment variables, never typed into the code:
    ALPHAVANTAGE_API_KEY, FRED_API_KEY

Run:  python data_sources.py          (yfinance demo, no key needed)
Educational code, not financial advice.
"""
import os
import subprocess
from io import StringIO

import pandas as pd


# ── 1. YFINANCE ──────────────────────────────────────────────────────────────

def get_yfinance(ticker, start="2019-01-01", end=None, interval="1d"):
    """OHLCV from Yahoo Finance, adjusted for splits and dividends.

    Limits: 1-minute bars only go back ~7 days and intraday bars ~60 days;
    no historical options chains; Yahoo may rate limit heavy use.
    """
    import yfinance as yf
    data = yf.download(ticker, start=start, end=end, interval=interval,
                       auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError(f"No data for {ticker}. Try: pip install -U yfinance")
    if isinstance(data.columns, pd.MultiIndex):  # newer yfinance
        data.columns = data.columns.get_level_values(0)
    return data


# ── 2. ALPHA VANTAGE ─────────────────────────────────────────────────────────

def get_alpha_vantage(symbol, api_key=None, outputsize="compact"):
    """Daily OHLCV from Alpha Vantage (TIME_SERIES_DAILY, unadjusted).

    Free key: https://www.alphavantage.co/support/#api-key
    outputsize="compact" = last 100 days; "full" may need a paid plan.
    """
    import requests
    api_key = api_key or os.environ.get("ALPHAVANTAGE_API_KEY")
    if not api_key:
        raise ValueError("Set the ALPHAVANTAGE_API_KEY environment variable")
    r = requests.get("https://www.alphavantage.co/query", timeout=30, params={
        "function": "TIME_SERIES_DAILY", "symbol": symbol,
        "outputsize": outputsize, "apikey": api_key})
    r.raise_for_status()
    return parse_alpha_vantage(r.json())


def parse_alpha_vantage(payload):
    """Turn Alpha Vantage's JSON into a date-indexed DataFrame."""
    key = next((k for k in payload if k.startswith("Time Series")), None)
    if key is None:
        # rate limit or bad key: Alpha Vantage answers 200 with a message
        msg = (payload.get("Note") or payload.get("Information")
               or payload.get("Error Message") or str(payload)[:200])
        raise RuntimeError(f"Alpha Vantage: {msg}")
    df = pd.DataFrame.from_dict(payload[key], orient="index").astype(float)
    df.columns = [c.split(". ", 1)[-1].title() for c in df.columns]
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


# ── 3. FRED ──────────────────────────────────────────────────────────────────

# a few useful series IDs (search more at https://fred.stlouisfed.org)
FRED_SERIES = {
    "VIXCLS": "VIX daily close",
    "DGS10": "10-year Treasury yield",
    "DGS2": "2-year Treasury yield",
    "T10Y2Y": "10-year minus 2-year spread (yield curve)",
    "FEDFUNDS": "Fed funds rate (monthly)",
    "CPIAUCSL": "CPI inflation index (monthly)",
    "UNRATE": "Unemployment rate (monthly)",
}


def get_fred(series_id="VIXCLS", api_key=None, start=None):
    """One FRED series as a pandas Series (pip install fredapi).

    Free key: https://fred.stlouisfed.org/docs/api/api_key.html
    Note: the VIX series is "VIXCLS", not "VIX".
    """
    from fredapi import Fred
    api_key = api_key or os.environ.get("FRED_API_KEY")
    if not api_key:
        raise ValueError("Set the FRED_API_KEY environment variable")
    data = Fred(api_key=api_key).get_series(series_id,
                                            observation_start=start)
    return data.dropna().rename(series_id)


def add_vix_filter(prices, vix, low=15, high=25):
    """Tag each trading day with a VIX regime: low / medium / high.

    Uses the PREVIOUS day's VIX close, so the filter only uses information
    you had before the trade.
    """
    out = prices.copy()
    out["vix"] = vix.reindex(out.index).ffill().shift(1)
    out["vix_regime"] = pd.cut(out["vix"], [0, low, high, float("inf")],
                               labels=["low", "medium", "high"],
                               right=False)
    return out


# ── 4. DOLTHUB (end-of-day options) ──────────────────────────────────────────
# Setup (once):
#   1. install dolt: https://docs.dolthub.com/introduction/installation
#   2. dolt clone post-no-preference/options      (large download)
# Then pass the cloned folder to get_dolthub_options().

# DoltHub column -> the column names options_backtest.py (Tutorial #4) uses.
# If the dataset renames a column, fix it here.
DOLT_TABLE = "option_chain"
DOLT_COLUMNS = {
    "date": "date",
    "act_symbol": "symbol",
    "expiration": "expiration",
    "strike": "strike",
    "call_put": "option_type",
    "bid": "bid",
    "ask": "ask",
    "vol": "iv",
    "delta": "delta",
    "gamma": "gamma",
    "theta": "theta",
    "vega": "vega",
}


def get_dolthub_options(repo_dir, symbol, start, end):
    """Query a local dolt clone and return a chain ready for Tutorial #4."""
    if not symbol.replace(".", "").isalnum():
        raise ValueError(f"bad symbol: {symbol}")
    start, end = (pd.Timestamp(d).strftime("%Y-%m-%d") for d in (start, end))
    cols = ", ".join(DOLT_COLUMNS)
    sql = (f"SELECT {cols} FROM {DOLT_TABLE} "
           f"WHERE act_symbol = '{symbol.upper()}' "
           f"AND date BETWEEN '{start}' AND '{end}'")
    result = subprocess.run(["dolt", "sql", "-q", sql, "-r", "csv"],
                            cwd=repo_dir, capture_output=True, text=True,
                            check=True)
    return dolthub_to_backtest_format(pd.read_csv(StringIO(result.stdout)))


def dolthub_to_backtest_format(raw):
    """Rename DoltHub columns and normalize values for options_backtest.py."""
    df = raw.rename(columns=DOLT_COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    df["expiration"] = pd.to_datetime(df["expiration"])
    df["option_type"] = df["option_type"].str.lower()      # Put -> put
    df["mid"] = (df["bid"] + df["ask"]) / 2
    return df


# ── 5. THETADATA (paid) ──────────────────────────────────────────────────────
# Needs a ThetaData subscription and the Theta Terminal running locally.
# This uses the v2 REST API; ThetaData also has a newer v3 API, so check
# https://docs.thetadata.us if these URLs stop working.

THETA_URL = "http://127.0.0.1:25510/v2"


def get_thetadata_option_eod(root, expiration, strike, right, start, end):
    """End-of-day history for one option contract from Theta Terminal.

    expiration/start/end: "2024-01-19"; strike in dollars; right "C" or "P".
    """
    import requests
    params = {
        "root": root.upper(),
        "exp": expiration.replace("-", ""),
        "strike": int(round(strike * 1000)),   # ThetaData uses 1/10 cents
        "right": right.upper(),
        "start_date": start.replace("-", ""),
        "end_date": end.replace("-", ""),
    }
    r = requests.get(f"{THETA_URL}/hist/option/eod", params=params,
                     timeout=60)
    r.raise_for_status()
    return parse_theta_response(r.json())


def parse_theta_response(payload):
    """ThetaData v2 JSON: header.format holds the column names."""
    df = pd.DataFrame(payload["response"], columns=payload["header"]["format"])
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df


# ── SURVIVORSHIP BIAS CHECK ──────────────────────────────────────────────────

def survivorship_warning(tickers, as_of_members):
    """Which of today's tickers were NOT in the index on your start date?

    as_of_members: the index members on the backtest start date (from a
    survivorship-free source). Tickers in today's list but not in that one
    were added later, usually after they had already gone up.
    """
    added_later = sorted(set(tickers) - set(as_of_members))
    dropped = sorted(set(as_of_members) - set(tickers))
    return {"added_later": added_later, "dropped_since": dropped}


if __name__ == "__main__":
    spy = get_yfinance("SPY", start="2019-01-01", end="2024-01-01")
    print(spy.tail())
    print(f"\n{len(spy)} trading days of SPY from yfinance")

    if os.environ.get("FRED_API_KEY"):
        vix = get_fred("VIXCLS", start="2019-01-01")
        tagged = add_vix_filter(spy, vix)
        print("\nSPY days by VIX regime (previous day's close):")
        print(tagged["vix_regime"].value_counts())
    else:
        print("\nSet FRED_API_KEY to also pull VIX from FRED.")

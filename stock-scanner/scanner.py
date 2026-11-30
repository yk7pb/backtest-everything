"""Stock scanner: find today's RSI-2 buy signals across the S&P 500.

From the Backtest Everything tutorial "How to Build a Stock Scanner in
Python". A backtest looks back over years; a scanner looks at TODAY.
Same code, different timing:

    1. download data   2. calculate the indicator
    3. filter by your threshold   4. output the list

To scan for something else, write a check function (see check_macd_cross,
check_volume_spike and check_golden_cross) and pass it to scan().

Run:
  python scanner.py                     # RSI-2 scan of the whole S&P 500
  python scanner.py AAPL MSFT NVDA      # just these tickers
  python scanner.py --check golden      # golden cross scan (macd, volume)

Educational code, not financial advice. A signal is not a trade: backtest
it first (Tutorial #3).
"""
import argparse
import time
from datetime import date
from io import StringIO

import pandas as pd

RSI_THRESHOLD = 10
# 1 year of daily bars: RSI-2 only needs a few days, but the 50-day trend
# filter needs 50 and the golden cross needs 200.
HISTORY = "1y"


# ── DATA ─────────────────────────────────────────────────────────────────────

def download(ticker, period=HISTORY):
    """Daily OHLCV from yfinance, adjusted for splits and dividends."""
    import yfinance as yf
    data = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if data.empty:
        raise ValueError(f"no data for {ticker}")
    data.index = data.index.tz_localize(None)
    return data


def get_sp500():
    """TODAY's S&P 500 list from Wikipedia: ticker -> sector."""
    import requests
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    html = requests.get(url, headers={"User-Agent": "stock-scanner/1.0"},
                        timeout=30).text
    table = pd.read_html(StringIO(html))[0]
    tickers = table["Symbol"].str.replace(".", "-", regex=False)  # BRK-B
    return dict(zip(tickers, table["GICS Sector"]))


# ── INDICATORS ───────────────────────────────────────────────────────────────

def calculate_rsi(close, period=2):
    """RSI with simple rolling averages (same as Tutorial #3)."""
    delta = close.diff()
    avg_gain = delta.clip(lower=0).rolling(period).mean()
    avg_loss = (-delta).clip(lower=0).rolling(period).mean()
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = rsi.where(avg_loss != 0, 100.0)               # no losses -> 100
    rsi = rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)  # flat
    return rsi.where(avg_gain.notna())


def days_oversold(rsi, threshold=RSI_THRESHOLD):
    """How many days in a row (ending today) RSI has been below threshold."""
    count = 0
    for value in reversed(rsi.tolist()):
        if value < threshold:
            count += 1
        else:
            break
    return count


def signal_strength(rsi, days, trend, threshold=RSI_THRESHOLD):
    """Score 0-100: 50 for how low RSI is, 30 for days oversold
    (maxes out at 5), 20 if the stock is in an uptrend."""
    rsi_score = (threshold - min(rsi, threshold)) / threshold * 50
    days_score = min(days, 5) / 5 * 30
    trend_score = 20 if trend == "UP" else 0
    return round(rsi_score + days_score + trend_score)


def crossed_above(fast, slow):
    """True if `fast` closed above `slow` today but not yesterday."""
    if len(fast) < 2 or pd.isna(slow.iloc[-2]):
        return False
    return fast.iloc[-1] > slow.iloc[-1] and fast.iloc[-2] <= slow.iloc[-2]


# ── CHECKS ───────────────────────────────────────────────────────────────────
# A check takes one stock's data and returns a dict of extra columns if the
# stock passes (an empty dict is fine), or None if it doesn't.

def check_rsi2(data, threshold=RSI_THRESHOLD):
    """RSI(2) below the threshold, plus trend, volume and signal strength."""
    close = data["Close"]
    rsi = calculate_rsi(close)
    today = rsi.iloc[-1]
    if pd.isna(today) or today >= threshold:
        return None
    sma50 = close.rolling(50).mean().iloc[-1]
    if pd.isna(sma50):
        trend = "?"                       # not enough history for SMA 50
    else:
        trend = "UP" if close.iloc[-1] > sma50 else "DOWN"
    days = days_oversold(rsi, threshold)
    return {
        "RSI": round(today, 1),
        "DaysOversold": days,
        "Trend": trend,
        "AvgVolume": int(data["Volume"].tail(20).mean()),
        "Strength": signal_strength(today, days, trend, threshold),
    }


def check_macd_cross(data):
    """MACD line crossed above its signal line today."""
    close = data["Close"]
    macd = (close.ewm(span=12, adjust=False).mean()
            - close.ewm(span=26, adjust=False).mean())
    signal = macd.ewm(span=9, adjust=False).mean()
    if len(close) < 35 or not crossed_above(macd, signal):
        return None
    return {"MACD": round(macd.iloc[-1], 3)}


def check_volume_spike(data, multiple=3):
    """Today's volume is at least `multiple` x the previous 20-day average."""
    avg = data["Volume"].shift(1).rolling(20).mean().iloc[-1]
    today = data["Volume"].iloc[-1]
    if pd.isna(avg) or avg == 0 or today < multiple * avg:
        return None
    return {"VolumeX": round(today / avg, 1)}


def check_golden_cross(data):
    """50-day average crossed above the 200-day average today."""
    close = data["Close"]
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    return {} if crossed_above(sma50, sma200) else None


CHECKS = {"rsi2": check_rsi2, "macd": check_macd_cross,
          "volume": check_volume_spike, "golden": check_golden_cross}


# ── SCAN ─────────────────────────────────────────────────────────────────────

def scan(tickers, check=check_rsi2, sectors=None, loader=download,
         pause=0.5):
    """Run `check` on every ticker and return the ones that pass.

    sectors: optional {ticker: sector} to add a Sector column.
    loader: function(ticker) -> OHLCV DataFrame (swap it out to test).
    """
    signals = []
    for n, ticker in enumerate(tickers, 1):
        try:
            data = loader(ticker)
            extra = check(data)
            if extra is not None:
                row = {"Ticker": ticker,
                       "Price": round(data["Close"].iloc[-1], 2),
                       "Date": data.index[-1].date()}
                if sectors:
                    row["Sector"] = sectors.get(ticker, "")
                signals.append({**row, **extra})
        except Exception as e:  # missing or delisted ticker, bad data
            print(f"  {ticker}: skipped ({e})")
        if n % 50 == 0:
            print(f"  scanned {n}/{len(tickers)}...")
        if pause:
            time.sleep(pause)  # be polite to Yahoo Finance
    result = pd.DataFrame(signals)
    if "Strength" in result.columns:
        result = result.sort_values(["Strength", "RSI"],
                                    ascending=[False, True])
    return result.reset_index(drop=True)


# ── ALERTS (optional) ────────────────────────────────────────────────────────

def send_alert(signals, subject="Scanner signals"):
    """Email the signal table using Python's built-in smtplib.

    Settings come from environment variables, never from the code:
      SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASSWORD, ALERT_TO
    With Gmail, SMTP_PASSWORD must be an app password.
    """
    import os
    import smtplib
    from email.message import EmailMessage
    if signals.empty:
        return
    msg = EmailMessage()
    msg["Subject"] = f"{subject}: {len(signals)} found"
    msg["From"] = os.environ["SMTP_USER"]
    msg["To"] = os.environ["ALERT_TO"]
    msg.set_content(signals.to_string(index=False))
    port = int(os.environ.get("SMTP_PORT", 587))
    with smtplib.SMTP(os.environ["SMTP_HOST"], port) as server:
        server.starttls()
        server.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
        server.send_message(msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scan stocks for signals")
    parser.add_argument("tickers", nargs="*",
                        help="tickers to scan (default: the S&P 500)")
    parser.add_argument("--check", choices=CHECKS, default="rsi2")
    args = parser.parse_args()

    if args.tickers:
        tickers, sectors = [t.upper() for t in args.tickers], None
    else:
        sectors = get_sp500()
        tickers = list(sectors)
    print(f"Scanning {len(tickers)} stocks for {args.check} signals...")

    results = scan(tickers, CHECKS[args.check], sectors)
    if results.empty:
        print("\nNo signals today. Nothing to buy is useful information too.")
    else:
        print(f"\n{len(results)} signals:\n")
        print(results.to_string(index=False))
        out = f"signals_{args.check}_{date.today()}.csv"
        results.to_csv(out, index=False)
        print(f"\nSaved {out}")

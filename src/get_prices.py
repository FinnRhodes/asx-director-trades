"""
Session 1: download daily prices for one ASX stock and the S&P/ASX 200,
turn them into daily returns, and save both to the data folder.

Run from the project folder:
    python src/get_prices.py            (defaults to CBA.AX)
    python src/get_prices.py BHP.AX     (any ASX ticker ending in .AX)
"""
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

TICKER = sys.argv[1].upper() if len(sys.argv) > 1 else "CBA.AX"
INDEX = "^AXJO"                       # S&P/ASX 200
START, END = "2023-01-01", "2026-12-31"

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)


def get_close(symbol: str) -> pd.Series:
    """Daily adjusted closing prices (dividends and splits accounted for)."""
    hist = yf.Ticker(symbol).history(start=START, end=END, auto_adjust=True)
    if hist.empty:
        raise SystemExit(f"No data for {symbol}. Check the ticker (ASX stocks end in .AX) and your internet.")
    close = hist["Close"]
    close.index = close.index.tz_localize(None).normalize()   # drop time zone, keep the date
    close.name = symbol
    return close


prices = pd.concat([get_close(TICKER), get_close(INDEX)], axis=1, join="inner").dropna()
returns = prices.pct_change().dropna()

stock = TICKER.replace(".AX", "")
prices.to_csv(DATA / f"prices_{stock}.csv")
returns.to_csv(DATA / f"returns_{stock}.csv")

# Quick checks, and a preview of the beta you'll estimate properly in session 5
beta = returns[TICKER].cov(returns[INDEX]) / returns[INDEX].var()
print(f"\n{TICKER} vs ASX 200, {prices.index[0]:%d %b %Y} to {prices.index[-1]:%d %b %Y}")
print(f"Trading days:            {len(returns)}")
print(f"Mean daily return:       {returns[TICKER].mean():.3%}  (index {returns[INDEX].mean():.3%})")
print(f"Daily volatility:        {returns[TICKER].std():.3%}  (index {returns[INDEX].std():.3%})")
print(f"Correlation with index:  {returns[TICKER].corr(returns[INDEX]):.2f}")
print(f"Beta (full period):      {beta:.2f}")
print(f"\nSaved data/prices_{stock}.csv and data/returns_{stock}.csv")

"""
Session 4: download daily prices for every stock in data/events.csv plus the
ASX 200, turn them into returns, and check that each event has enough data.

    python src/get_event_prices.py

Reads
  data/events.csv            from session 3
  data/ticker_map.csv        optional: ASX codes that changed, e.g. Z1P -> ZIP
Writes
  data/prices_all.csv        daily adjusted close, one column per stock (+ ^AXJO)
  data/returns_all.csv       daily returns, same layout
  data/event_coverage.csv    for each event: day 0, data available, and whether it's usable

Day 0 is the first trading day on or after the event date.
Estimation window: trading days -250 to -30. Event window: -5 to +20.
"""
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
START = "2021-06-01"                    # a full year of history before the first 2023 event
INDEX = "^AXJO"
EST = (-250, -30)                       # estimation window (trading days)
WIN = (-5, 20)                          # event window (trading days)
MIN_EST_DAYS = 120                      # minimum valid returns in the estimation window
CHUNK = 50

events = pd.read_csv(DATA / "events.csv", parse_dates=["event_date"])
tickers = sorted(events.ticker.astype(str).unique())

mapping = {}
map_path = DATA / "ticker_map.csv"
if map_path.exists():
    m = pd.read_csv(map_path)
    mapping = dict(zip(m.ticker.astype(str), m.yahoo.astype(str)))
symbol = {t: mapping.get(t, f"{t}.AX") for t in tickers}


def download(symbols):
    """Adjusted closes for a list of Yahoo symbols, one column each."""
    df = yf.download(symbols, start=START, auto_adjust=True, progress=False, threads=True)
    if df.empty:
        return pd.DataFrame()
    close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": symbols[0]})
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    return close


print(f"Downloading {len(tickers)} stocks and the ASX 200 from {START}, {CHUNK} at a time...")
frames = [download([INDEX])]
syms = list(dict.fromkeys(symbol.values()))
for i in range(0, len(syms), CHUNK):
    frames.append(download(syms[i:i + CHUNK]))
    print(f"  {min(i + CHUNK, len(syms))}/{len(syms)}", flush=True)
    time.sleep(2)                       # be gentle with Yahoo

prices = pd.concat(frames, axis=1)
prices = prices.loc[:, ~prices.columns.duplicated()]
prices = prices.rename(columns={v: k for k, v in symbol.items()})      # back to plain ASX codes
prices = prices[prices[INDEX].notna()].sort_index()                    # ASX trading days only
prices = prices.where(prices > 0)                                      # zero or negative prices are errors

returns = prices.pct_change(fill_method=None)
extreme = (returns.drop(columns=INDEX).abs() > 0.5).sum().sum()
prices.to_csv(DATA / "prices_all.csv")
returns.to_csv(DATA / "returns_all.csv")

missing = [t for t in tickers if t not in prices.columns or prices[t].notna().sum() == 0]

# Coverage check, event by event
days = returns.index
rows = []
for _, e in events.iterrows():
    pos = days.searchsorted(e.event_date)          # first trading day on or after the event
    row = {"event_id": e.event_id, "ticker": e.ticker, "day0": days[pos].date() if pos < len(days) else None}
    if e.ticker in missing or pos >= len(days):
        rows.append({**row, "est_days": 0, "days_after": 0, "window_complete": False, "usable": False,
                     "reason": "no prices" if e.ticker in missing else "after last price"})
        continue
    r = returns[e.ticker]
    est = r.iloc[max(pos + EST[0], 0): max(pos + EST[1] + 1, 0)]
    after = r.iloc[pos: pos + WIN[1] + 1]
    before = r.iloc[max(pos + WIN[0], 0): pos]
    est_days = int(est.notna().sum())
    days_after = int(after.notna().sum()) - 1                         # trading days after day 0 with data
    window_complete = before.notna().sum() == -WIN[0] and days_after == WIN[1]
    reason = ""
    if est_days < MIN_EST_DAYS:
        reason = "short price history before the event"
    elif pd.isna(r.iloc[pos]):
        reason = "no price on day 0 (suspended?)"
    rows.append({**row, "est_days": est_days, "days_after": max(days_after, 0),
                 "window_complete": bool(window_complete), "usable": reason == "", "reason": reason})

cov = pd.DataFrame(rows).merge(events[["event_id", "side", "in_asx200"]], on="event_id")
cov.to_csv(DATA / "event_coverage.csv", index=False)

print("\n--- Prices ---")
print(f"Trading days: {len(prices)}  ({prices.index[0]:%d %b %Y} to {prices.index[-1]:%d %b %Y})")
print(f"Stocks with prices: {len(tickers) - len(missing)} of {len(tickers)}")
print(f"Daily moves over 50% (check these in session 5): {extreme}")
if missing:
    print(f"No prices for {len(missing)} codes (delisted, renamed or wrong). First 20: {', '.join(missing[:20])}")
    print("  For renamed stocks, add rows to data/ticker_map.csv (columns: ticker,yahoo) and rerun.")

print("\n--- Events ---")
for label, c in [("All", cov), ("ASX 200", cov[cov.in_asx200 == True])]:
    u = c[c.usable]
    print(f"{label}: {len(u)} of {len(c)} usable ({(u.side == 'buy').sum()} buys, {(u.side == 'sell').sum()} sells); "
          f"{u.window_complete.sum()} have the full -5 to +20 window")
print(cov[~cov.usable].reason.value_counts().to_string())
print("\nSaved data/prices_all.csv, data/returns_all.csv and data/event_coverage.csv")

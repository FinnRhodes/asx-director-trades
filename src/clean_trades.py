"""
Session 3: clean data/trades_raw.csv into the sample used in the event study.

    python src/clean_trades.py

Reads
  data/trades_raw.csv           from session 2
  data/corrections.csv          hand fixes to individual trades (typos in the source)
  data/asx200_constituents.csv  current ASX 200 list from Market Index (optional)

Writes
  data/trades_clean.csv         one row per trade, with the reason any row was dropped
  data/events.csv               one row per event: trades in the same stock, same
                                direction, within 7 days of the first, become one event
  data/sample_log.csv           how many rows each step removed (for the write-up)
  data/verify_sample.csv        50 random events to check by hand (made once, never overwritten)
"""
import re
from io import StringIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
START = pd.Timestamp("2023-01-01")      # first trade date in the sample
MIN_VALUE = 10_000                       # Market Index's own threshold for its weekly lists
MAX_LAG = 40                             # days from trade to article; longer = stale or misread
EVENT_WINDOW = 7                         # days: trades this close together form one event

log = []


def step(name, before, after):
    log.append({"step": name, "rows_before": before, "rows_removed": before - after, "rows_after": after})
    print(f"{name:<55} {before:>6} -> {after:>6}  (-{before - after})")


def read_csv_skipping_notes(path):
    lines = path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    return pd.read_csv(StringIO("\n".join(l for l in lines if l.strip() and not l.lstrip().startswith("#"))))


def name_key(name):
    """'Steadfast Group Ltd' -> 'steadfast'  (for matching company names to tickers)."""
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    drop = {"ltd", "limited", "group", "holdings", "holding", "the", "corporation", "corp", "inc", "plc", "co", "company", "nl"}
    return " ".join(w for w in s.split() if w not in drop)


t = pd.read_csv(DATA / "trades_raw.csv", parse_dates=["trade_date", "article_date"])
t["drop_reason"] = ""
print(f"Loaded {len(t)} rows from data/trades_raw.csv\n")

# 1. Hand corrections (typos in the source pages), applied before anything else
corr_path = DATA / "corrections.csv"
if corr_path.exists():
    corr = pd.read_csv(corr_path)
    for _, c in corr.iterrows():
        hit = (t.ticker == c.ticker) & (t.director == c.director) & (t.value.round() == round(c.value))
        if c.field == "trade_date":
            t.loc[hit, "trade_date"] = pd.Timestamp(c.new_value)
        else:
            t.loc[hit, c.field] = c.new_value
        print(f"Correction: {c.ticker} {c.director} {c.field} -> {c.new_value} ({hit.sum()} row)")

# 2. Dates that landed in the Type column (shuffled columns in a few older tables)
moved = t.trade_date.isna() & t.type_raw.astype(str).str.match(r"^\s*\d{1,2}/\d{1,2}/\d{2,4}\s*$")
t.loc[moved, "trade_date"] = pd.to_datetime(t.loc[moved, "type_raw"].str.strip(), dayfirst=True, format="mixed", errors="coerce")
t["trade_date"] = pd.to_datetime(t["trade_date"], errors="coerce")
t.loc[t.trade_date.dt.year < 2000, "trade_date"] = pd.NaT             # typos like '13/6/023' (year 23) become blank
print(f"Moved {moved.sum()} dates out of the Type column (their buy/sell side is unknown)")

# 3. Month-first dates: if swapping day and month puts the trade just before its article, swap
lag = (t.article_date - t.trade_date).dt.days
# (weekly articles cover the previous week or two, so a swapped date 0-14 days before the
#  article beats an original date more than 14 days before it, or on a weekend)
cand = t.article_date.notna() & t.trade_date.notna() & (t.trade_date.dt.day <= 12) & (t.trade_date.dt.day != t.trade_date.dt.month)
swapped = pd.to_datetime(dict(year=t.trade_date.dt.year, month=t.trade_date.dt.day, day=t.trade_date.dt.month), errors="coerce")
new_lag = (t.article_date - swapped).dt.days
bad_now = (lag > 14) | (lag < 0) | (t.trade_date.dt.dayofweek >= 5)
fix = cand & (swapped.dt.dayofweek < 5) & (
    (bad_now & new_lag.between(0, 14)) | (((lag > MAX_LAG) | (lag < 0)) & new_lag.between(0, MAX_LAG)))
t.loc[fix, "trade_date"] = swapped[fix]
print(f"Fixed {fix.sum()} month-first dates")

# 4. Missing tickers: match the company name to a ticker seen elsewhere in the data
names = t.dropna(subset=["ticker"]).assign(key=lambda d: d.company.map(name_key))
lookup = names.groupby("key").ticker.agg(lambda s: s.mode().iloc[0]).to_dict()
missing = t.ticker.isna() & t.company.notna()
t.loc[missing, "ticker"] = t.loc[missing, "company"].map(name_key).map(lookup)
print(f"Filled {(missing & t.ticker.notna()).sum()} of {missing.sum()} missing tickers from company names\n")

# 5. ASX 200 flag (current constituents; see the survivorship note in the README)
cons_path = DATA / "asx200_constituents.csv"
if cons_path.exists():
    cons = read_csv_skipping_notes(cons_path)
    code_col = next(c for c in cons.columns if "code" in c.lower() or "ticker" in c.lower())
    asx200 = set(cons[code_col].astype(str).str.upper().str.replace(".AX", "", regex=False).str.strip())
    t["in_asx200"] = t.ticker.isin(asx200)
    print(f"ASX 200 list: {len(asx200)} codes; {t.in_asx200.sum()} trades are in ASX 200 stocks\n")
else:
    t["in_asx200"] = pd.NA
    print("No data/asx200_constituents.csv yet, so the ASX 200 flag is left blank\n")


# 6. Filters, in order, each recorded in the sample log
def drop(mask, reason):
    before = (t.drop_reason == "").sum()
    t.loc[mask & (t.drop_reason == ""), "drop_reason"] = reason
    step(reason, before, (t.drop_reason == "").sum())


lag = (t.article_date - t.trade_date).dt.days
drop(~t.side.isin(["buy", "sell"]), "Not an on-market buy or sell (issues, options, unknown)")
drop(t.ticker.isna(), "No ticker")
drop(t.trade_date.isna(), "No trade date")
drop(t.trade_date < START, "Traded before 2023")
drop(t.article_date.notna() & ((lag > MAX_LAG) | (lag < 0)), f"Trade more than {MAX_LAG} days before its article (stale)")
drop(t.value.isna() | (t.value < MIN_VALUE), f"Value under ${MIN_VALUE:,}")

# Same trade reported for two directors (joint holdings): same stock, day, side and value
dup = t[t.drop_reason == ""].duplicated(subset=["ticker", "trade_date", "side", "value"], keep="first")
drop(t.index.isin(dup[dup].index), "Same trade listed under two directors (joint holding)")

keep = t[t.drop_reason == ""].sort_values(["ticker", "side", "trade_date"]).copy()

# 7. Group trades into events
event_ids, current, start, prev_key = [], 0, None, None
for _, r in keep.iterrows():
    key = (r.ticker, r.side)
    if key != prev_key or (r.trade_date - start).days > EVENT_WINDOW:
        current += 1
        start = r.trade_date
    event_ids.append(current)
    prev_key = key
keep["event_id"] = event_ids
t["event_id"] = keep["event_id"]

events = keep.groupby("event_id").agg(
    ticker=("ticker", "first"), company=("company", "first"), side=("side", "first"),
    event_date=("trade_date", "min"), last_trade=("trade_date", "max"),
    n_trades=("trade_date", "size"), n_directors=("director", "nunique"),
    total_value=("value", "sum"), in_asx200=("in_asx200", "first"),
).reset_index()

# Flag stocks where directors bought and sold within the same month (mixed signals)
events = events.sort_values(["ticker", "event_date"])
opp = []
for _, r in events.iterrows():
    other = events[(events.ticker == r.ticker) & (events.side != r.side)]
    opp.append(bool(((other.event_date - r.event_date).dt.days.abs() <= 30).any()))
events["mixed_signal"] = opp

# 8. Random check sample: 50 events to look up on ASX announcements (Appendix 3Y)
verify_path = DATA / "verify_sample.csv"
if not verify_path.exists() and events.in_asx200.notna().any():   # made once, from ASX 200 events
    pool = events[events.in_asx200 == True]
    sample = pool.sample(min(50, len(pool)), random_state=42).sort_values("event_date")
    sample = sample[["event_id", "ticker", "company", "side", "event_date", "total_value"]].assign(
        announcement_date="", trade_matches_notice="", notes="")
    sample.to_csv(verify_path, index=False)
    print("Saved data/verify_sample.csv: 50 events to check against their Appendix 3Y notices")

t.to_csv(DATA / "trades_clean.csv", index=False)
events.sort_values("event_date").to_csv(DATA / "events.csv", index=False)
pd.DataFrame(log).to_csv(DATA / "sample_log.csv", index=False)

print("\n--- Sample ---")
print(f"Trades kept: {len(keep)}  ->  events: {len(events)} "
      f"({(events.side == 'buy').sum()} buys, {(events.side == 'sell').sum()} sells)")
print(f"Event dates: {events.event_date.min():%d %b %Y} to {events.event_date.max():%d %b %Y}")
print(f"Events with several directors: {(events.n_directors > 1).sum()}   Mixed buy/sell within 30 days: {events.mixed_signal.sum()}")
if events.in_asx200.notna().any():
    a = events[events.in_asx200 == True]
    print(f"ASX 200 events: {len(a)} ({(a.side == 'buy').sum()} buys, {(a.side == 'sell').sum()} sells)")
print(f"Median event value: ${events.total_value.median():,.0f}")
print("\nSaved data/trades_clean.csv, data/events.csv and data/sample_log.csv")

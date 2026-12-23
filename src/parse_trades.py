"""
Session 2: read every director-trade source in data/raw/ and build one
standardised list, data/trades_raw.csv.

Sources it reads:
  data/raw/*.csv              Market Index "200 most recent" CSV downloads
  data/raw/articles/*.html    saved Market Index weekly Insider Trades articles
  data/trades_manual.csv      any trades you typed in by hand (optional)

    python src/parse_trades.py
"""
import re
from io import StringIO
from pathlib import Path

import lxml.html
import pandas as pd
from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "trades_raw.csv"
MANUAL = ROOT / "data" / "trades_manual.csv"

COLUMNS = ["ticker", "company", "director", "side", "type_raw", "trade_date",
           "shares", "price", "value", "on_market", "notes", "source", "article_date"]

# Header words -> our column names (first match wins)
HEADER_MAP = [
    ("ticker", ["code", "ticker", "asx code", "symbol"]),
    ("company", ["company", "name", "stock"]),
    ("director", ["director", "insider", "person"]),
    ("type_raw", ["type", "transaction", "nature", "trade"]),
    ("trade_date", ["date"]),
    ("shares", ["amount", "shares", "quantity", "qty", "volume", "number"]),
    ("price", ["price", "avg price", "average price"]),
    ("value", ["value", "consideration", "total"]),
    ("notes", ["notes", "comment", "details"]),
]


def map_headers(cols):
    mapping, used = {}, set()
    for col in cols:
        c = re.sub(r"\s+", " ", str(col)).strip().lower()
        for target, words in HEADER_MAP:
            if target in used:
                continue
            if any(c == w or c.startswith(w) or w in c.split() for w in words):
                mapping[col] = target
                used.add(target)
                break
    return mapping


def money(x):
    """'$1.2M' -> 1200000, '250,000' -> 250000, '-' -> NaN."""
    if pd.isna(x):
        return float("nan")
    s = str(x).replace(",", "").replace("$", "").replace("A", "").strip().upper()
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*([KMB])?", s)
    if not m:
        return float("nan")
    return abs(float(m.group(1)) * {"K": 1e3, "M": 1e6, "B": 1e9}.get(m.group(2), 1))


def side_of(text):
    t = str(text).lower()
    if any(w in t for w in ["buy", "purchase", "acqui", "bought"]):
        return "buy"
    if any(w in t for w in ["sell", "sale", "sold", "dispos"]):
        return "sell"
    return "other"


def ticker_of(row):
    """ASX code from a Code column, or from 'Company (ABC)' / 'ASX: ABC' text."""
    code = re.sub(r"(?i)^asx[:\s-]*", "", str(row.get("ticker", "")).strip()).upper()
    if re.fullmatch(r"[A-Z0-9]{3,4}", code):
        return code
    text = str(row.get("company", ""))
    m = re.search(r"\(([A-Z0-9]{3,4})\)|ASX[:\s-]+([A-Z0-9]{3,4})\b", text)
    if m:
        return m.group(1) or m.group(2)
    m = re.match(r"([A-Z0-9]{3,4})\b", text.strip())
    return m.group(1) if m else None


def article_date_of(html):
    for pat in [r'"datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})', r'article:published_time"\s+content="(\d{4}-\d{2}-\d{2})',
                r'datetime="(\d{4}-\d{2}-\d{2})']:
        m = re.search(pat, html)
        if m:
            return pd.Timestamp(m.group(1))
    return pd.NaT


def parse_date(s, ref):
    """Day-first dates; adds the year from the article date when it's missing."""
    s = str(s).strip()
    if s in ("", "nan", "-"):
        return pd.NaT
    has_year = re.search(r"\b(19|20)\d{2}\b|\d{1,2}/\d{1,2}/\d{2,4}", s)
    if not has_year and pd.notna(ref):
        d = pd.to_datetime(f"{s} {ref.year}", dayfirst=True, errors="coerce")
        if pd.notna(d) and d > ref + pd.Timedelta(days=10):
            d -= pd.DateOffset(years=1)          # December trades in a January article
        return d
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


def tables_with_headings(html):
    """Every table in an article, with the nearest heading above it."""
    doc = lxml.html.fromstring(html)
    order = list(doc.iter())
    pos = {el: i for i, el in enumerate(order)}
    heads = [el for el in order if el.tag in ("h1", "h2", "h3", "h4")]
    out = []
    for t in doc.iter("table"):
        above = [h for h in heads if pos[h] < pos[t]]
        heading = " ".join(above[-1].text_content().split()) if above else ""
        try:
            df = pd.read_html(StringIO(etree.tostring(t, encoding="unicode")), flavor="lxml")[0]
        except ValueError:
            continue
        out.append((df, heading))
    return out


def standardise(df, source, ref=pd.NaT, heading=""):
    df = df.rename(columns=map_headers(df.columns))
    df = df.loc[:, ~df.columns.duplicated()]
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA
    df["ticker"] = df.apply(ticker_of, axis=1)
    if df["type_raw"].isna().all():
        # Older articles have no Type column: the heading above the table says buys or sells
        h = heading.lower()
        if "sell" in h or "sold" in h:
            df["type_raw"] = "Sell"
        elif "buy" in h or "bought" in h or ("bought" in source and "sold" not in source):
            df["type_raw"] = "Buy"
    text = df["type_raw"].astype(object).fillna("").astype(str) + " " + df["notes"].astype(object).fillna("").astype(str)
    df["side"] = text.map(side_of)
    df["on_market"] = text.str.lower().str.contains("on.?market", regex=True)
    df["trade_date"] = df["trade_date"].map(lambda s: parse_date(s, ref))
    for c in ("shares", "price", "value"):
        df[c] = df[c].map(money)
    if source.endswith((".html", ".htm")):
        df["on_market"] = True                   # the weekly articles only cover on-market trades
    df["source"] = source
    df["article_date"] = ref
    return df[COLUMNS]


frames, no_table = [], []

def read_csv_skipping_notes(f):
    """Market Index CSVs start with '#' note lines before the header row."""
    lines = f.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    body = [l for l in lines if l.strip() and not l.lstrip().startswith("#")]
    return pd.read_csv(StringIO("\n".join(body)))


for f in sorted(RAW.glob("*.csv")):
    frames.append(standardise(read_csv_skipping_notes(f), f.name))
    print(f"CSV      {f.name}: {len(frames[-1])} rows")

for f in sorted((RAW / "articles").glob("*.htm*")):
    html = f.read_text(encoding="utf-8", errors="ignore")
    ref = article_date_of(html)
    keep = [(t, h) for t, h in tables_with_headings(html)
            if {"director", "trade_date"} & set(map_headers(t.columns).values()) and len(t) > 0]
    if not keep:
        no_table.append(f.name)
        continue
    rows = pd.concat([standardise(t, f.name, ref, h) for t, h in keep])
    frames.append(rows)
    print(f"Article  {f.name}: {len(rows)} rows (published {ref:%d %b %Y})" if pd.notna(ref) else f"Article  {f.name}: {len(rows)} rows")

if MANUAL.exists():
    frames.append(standardise(pd.read_csv(MANUAL), MANUAL.name))
    print(f"Manual   {MANUAL.name}: {len(frames[-1])} rows")
else:
    pd.DataFrame(columns=["ticker", "company", "director", "type", "date", "shares", "price", "value", "notes"]).to_csv(MANUAL, index=False)

if not frames:
    raise SystemExit("No sources found. Put the Market Index CSV in data/raw/ and articles in data/raw/articles/.")

trades = pd.concat(frames, ignore_index=True)
trades["trade_date"] = pd.to_datetime(trades["trade_date"], errors="coerce")
before = len(trades)
trades = trades.drop_duplicates(subset=["ticker", "director", "trade_date", "side", "value"])
trades = trades.sort_values("trade_date", ascending=False)
trades.to_csv(OUT, index=False)

bs = trades[trades["side"].isin(["buy", "sell"])]
print("\n--- Report ---")
print(f"Rows: {len(trades)} ({before - len(trades)} duplicates removed)")
print(f"Buys: {(trades.side == 'buy').sum()}   Sells: {(trades.side == 'sell').sum()}   Other (issues, DRP, options): {(trades.side == 'other').sum()}")
if bs["trade_date"].notna().any():
    print(f"Buy/sell trade dates: {bs.trade_date.min():%d %b %Y} to {bs.trade_date.max():%d %b %Y}")
print(f"Missing ticker: {trades.ticker.isna().sum()}   Missing date: {trades.trade_date.isna().sum()}   Missing value: {trades.value.isna().sum()}")
print(f"Most traded tickers: {', '.join(bs.ticker.value_counts().head(10).index.astype(str))}")
if no_table:
    print(f"\nNo table found in {len(no_table)} article(s); add their trades to data/trades_manual.csv by hand:")
    for n in no_table:
        print("  " + n)
print(f"\nSaved {OUT.relative_to(ROOT)}")

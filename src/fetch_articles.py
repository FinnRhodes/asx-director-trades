"""
Session 2 (helper): download Market Index's weekly "Insider Trades" articles
so parse_trades.py can read their tables offline.

    python src/fetch_articles.py

It finds article links three ways (the category page, its numbered pages and
the site's sitemap), waits 3 seconds between requests and skips articles
already saved. If the site blocks it, save the articles yourself instead.
"""
import re
import time
from pathlib import Path

import requests

BASE = "https://www.marketindex.com.au"
CATEGORY = BASE + "/news/category/director-transactions"
DELAY = 3
KEYWORDS = ("insider-trades", "insiders-are-buying", "directors-bought", "directors-are-buying",
            "directors-bought-and-sold", "director-transactions-")

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "articles"
RAW.mkdir(parents=True, exist_ok=True)
LINKS_FILE = RAW.parent / "article_links.txt"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) student research project"}
NEWS_LINK = re.compile(r'(?:https://www\.marketindex\.com\.au)?(/news/[a-z0-9\-]+)')


def get(url, allow_missing=False):
    r = requests.get(url, headers=HEADERS, timeout=30)
    time.sleep(DELAY)
    if r.status_code in (401, 403, 429):
        raise SystemExit(f"\nBlocked ({r.status_code}) at {url}\nSave the remaining articles manually instead.")
    if r.status_code == 404 and allow_missing:
        return ""
    r.raise_for_status()
    return r.text


def wanted(path):
    return any(k in path for k in KEYWORDS) and "/category/" not in path


links = set(LINKS_FILE.read_text().split()) if LINKS_FILE.exists() else set()
start = len(links)

# 1. Category page and numbered pages (tries the common URL patterns)
for pattern in ("{c}?page={n}", "{c}/page/{n}", "{c}?p={n}"):
    for n in range(1, 60):
        url = CATEGORY if n == 1 else pattern.format(c=CATEGORY, n=n)
        found = {BASE + p for p in NEWS_LINK.findall(get(url, allow_missing=True)) if wanted(p)}
        new = found - links
        print(f"{url}: {len(new)} new", flush=True)
        links |= found
        if not new and n > 1:
            break

# 2. Sitemap: only the news sections (the full sitemap also lists every company page)
def sitemap_urls(url, depth=0):
    print(f"Checking {url}")
    xml = get(url, allow_missing=True)
    out = set()
    for loc in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml):
        if loc.endswith(".xml"):
            if depth < 2 and any(k in loc.lower() for k in ("news", "post", "article")):
                out |= sitemap_urls(loc, depth + 1)
        elif "/news/" in loc and wanted(loc.split("marketindex.com.au")[-1]):
            out.add(loc.rstrip("/"))
    return out

found = sitemap_urls(BASE + "/sitemap.xml")
print(f"Sitemap: {len(found - links)} new")
links |= found

LINKS_FILE.write_text("\n".join(sorted(links)))
print(f"\n{len(links)} article links in total ({len(links) - start} new), saved to data/raw/article_links.txt")

saved = 0
for url in sorted(links):
    out = RAW / (url.rstrip("/").rsplit("/", 1)[-1] + ".html")
    if out.exists():
        continue
    out.write_text(get(url), encoding="utf-8")
    saved += 1
    print(f"Saved {out.name}")
print(f"\nDone: {saved} new articles saved to data/raw/articles/")

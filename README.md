# Do ASX directors' share trades predict returns?

An event study of on-market share trades by ASX 200 directors, January 2023 to December 2026.

**Read the 2-page write-up: [REPORT.md](REPORT.md)**

![Average cumulative abnormal return around director trades](figures/fig1_caar.png)

## Findings

- **Directors are contrarians.** ASX 200 stocks fall about 1.3% (relative to normal) in the week before directors buy, and rise about 1% before they sell.
- **The market follows.** After director buys, stocks beat normal by **+0.75% in the next week**. After director sales, they lag by **−2.8% over the next month**. Both are significant at 1%.
- **The public notices are usable.** Starting two days after the trade, when the ASX notice is usually out, buys still earn +0.66% by day 5 and sells lose −3.1% by day 20, before costs.
- **Several directors buying together is the strongest signal:** +1.1% in the week after.
- **The week-after-buys result survives every robustness check** (overlapping events, serial traders, bad data, size, period, clustered standard errors). The sell result is smaller under a simpler market-adjusted model.

## Data

- **Director trades:** Market Index director transactions and weekly Insider Trades articles. 2,616 trades became 1,573 events (676 ASX 200). A random sample of 50 was checked against ASX Change of Director's Interest Notices: 48 matched, a median of 1 day after the trade.
- **Prices:** Yahoo Finance via yfinance (daily adjusted close), benchmark ^AXJO.

## Method

Market model estimated over trading days −250 to −30, with an event window of −5 to +20 and day 0 as the first trade date of each event. Tests: t-test, BMP standardised test, sign test, and t-test clustered by calendar month.

## How to run

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Then run the scripts in order:

| Step | Script | Output |
|---|---|---|
| 1 | `src/get_prices.py` | test download (CBA vs ASX 200) |
| 2 | `src/fetch_articles.py`, `src/parse_trades.py` | `data/trades_raw.csv` |
| 3 | `src/clean_trades.py` | `data/trades_clean.csv`, `data/events.csv` |
| 4 | `src/get_event_prices.py` | `data/returns_all.csv`, `data/event_coverage.csv` |
| 5 | `src/abnormal_returns.py` | `data/event_params.csv`, `data/abnormal_returns.csv` |
| 6 | `src/car_tests.py` | `results/car_tests.csv`, `results/caar_daily.csv` |
| 7 | `src/robustness.py` | `results/robustness.csv` |
| 8 | `src/make_charts.py` | `figures/*.png` |

## Status

- [x] Session 1: setup and price download
- [x] Session 2: collect trades
- [x] Session 3: clean and classify trades
- [x] Session 4: prices for every event
- [x] Session 5: market model and abnormal returns
- [x] Session 6: CARs and t-tests
- [x] Session 7: splits and robustness
- [x] Session 8: charts and write-up

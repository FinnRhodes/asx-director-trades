# Do ASX directors' share trades predict returns?

An event study of on-market share trades by ASX 200 directors, 2024 to 2026.

## Question

Do ASX 200 share prices move after directors buy or sell their own company's shares on market, and does the market react when the trade is announced? I measure abnormal returns, using a market model estimated against the S&P/ASX 200, around each Appendix 3Y announcement, and compare buys with sells, large trades with small ones, and the trade date with the announcement date.

## Data

- Director trades: Market Index director transactions and weekly Insider Trades summaries, checked against Appendix 3Y notices
- Prices: Yahoo Finance via yfinance (daily adjusted close), benchmark ^AXJO

## Status

- [x] Session 1: setup and price download
- [x] Session 2: collect trades
- [x] Session 3: clean and classify trades
- [ ] Session 4: prices for every event
- [ ] Session 5: market model and abnormal returns
- [ ] Session 6: CARs and t-tests
- [ ] Session 7: splits and robustness
- [ ] Session 8: charts and write-up

## How to run

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/get_prices.py
```

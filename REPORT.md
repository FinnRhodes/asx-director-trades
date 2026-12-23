# Do ASX directors know something? An event study of director trades, 2023–2026

**Finnbarr Rhodes** · Bachelor of Advanced Business (Honours), Finance and Business Analytics, UQ · December 2026

## The question

Company directors must tell the ASX when they buy or sell shares in their own company, usually within a few days. If directors know more about their company than the market does, their trades should predict where the share price goes next. This project tests that for ASX 200 companies, and asks whether an investor could use the public notices.

## Data

- **Trades:** 2,616 director transactions collected from Market Index's weekly insider trades articles and director transaction tables (164 articles), covering January 2023 to December 2026.
- **Cleaning:** kept on-market buys and sells of at least $10,000, fixed date errors (for example, US-style dates), and removed duplicates from joint holdings. Trades in the same company, in the same direction, within 7 days were combined into one **event**. That gave 1,573 events, of which **676 are in ASX 200 companies**.
- **Check against the source:** for a random sample of 50 ASX 200 events, I found the matching *Change of Director's Interest Notice* on the ASX for 48. The notice was lodged a median of **1 day** after the trade.
- **Prices:** daily prices from Yahoo Finance for every stock and the S&P/ASX 200 index. 675 of the 676 ASX 200 events had enough price history to use.

## Method

A standard event study (the approach used in academic finance to measure how prices react to news):

1. **Normal behaviour.** For each event, I estimated how the stock usually moves with the market over trading days −250 to −30 before the trade (the *market model*: stock return = α + β × index return). The median beta is 0.98.
2. **Abnormal return.** On each day from −5 to +20, the actual return minus what the model predicted. Adding these up gives the **cumulative abnormal return (CAR)**.
3. **Tests.** Whether the average CAR is different from zero: a standard t-test, the BMP test (which stops a few volatile stocks dominating), a sign test (share of positive CARs), and a t-test with standard errors clustered by month, so that trades exposed to the same market news don't overstate the certainty.
4. **Robustness.** Reran everything with a simpler market-adjusted model (stock minus index) and on 12 cuts of the sample.

## Results

![Average CAR around director trades](figures/fig1_caar.png)

| ASX 200, market model | Buys (n≈495) | Sells (n≈170) |
|---|---|---|
| 5 days before the trade | **−1.29%*** | +0.96%** |
| Trade day and the day after | +0.06% | +0.32% |
| Day 0 to +5 | **+0.75%*** | −0.66%* |
| Day 0 to +20 | **+0.97%** | **−2.82%*** |

\* p < 0.10, \** p < 0.05, \*** p < 0.01 (t-test). Bold = significant at 5% or better on both the t-test and the BMP test.

**1. Directors trade against recent moves.** Before a director buys, the stock has underperformed by about 1.3% over the previous week. Before a sale, it has outperformed by about 1%. Directors behave like contrarians: they buy after falls and sell after rises.

**2. The market then moves the way the director bet.** After buys, stocks beat normal by **0.75% in the following week**. After sales, they lag by **2.8% over the following month**, and only 35% of sold stocks beat normal over that month. There is no jump on the trade day itself, consistent with the public notice arriving a day or so later.

**3. An outside investor could have used it, before costs.** Starting from day +2, by which time the notice is usually public, buys still earn **+0.66%** by day +5 (t = 3.9), and sells lose **−3.1%** by day +20 (t = −4.8). Both hold under the market-adjusted model: +0.78% and −1.7%.

**4. Several directors buying together is the strongest buy signal.** When two or more directors buy within a week, the stock has usually fallen sharply first (about −4%), and then gains 1.1% in the following week and 1.5% over the month, compared with 0.6% and 0.8% for a single director.

![Buys by one director vs several](figures/fig2_directors.png)

## Does it hold up?

![Robustness checks](figures/fig3_robustness.png)

The **week after buys** stays significant in every check:
- removing overlapping events (129 events where the same company traded within 28 trading days);
- removing serial traders (for example, WiseTech's founders selling on a schedule);
- removing events with bad or illiquid price data, unverified events, and mixed buy-and-sell events;
- splitting by trade size and by period;
- applying all filters at once, which gives +0.97%.

**Sells over the month** stay between −2.5% and −3.3% in every check except the 20 events where several directors sold together. Under the market-adjusted model the effect is smaller (−1.3%): significant at 5% on the plain t-test, only at 10% with clustering, and not on the BMP test. So part of the sell result depends on the beta adjustment.

The **month after buys** is the weakest result. It falls to borderline significance once overlapping events are removed, so most of the buy signal arrives in the first week.

## Caveats

- **Short sample.** Four years, and only 169 ASX 200 sell events.
- **Day 0 is the trade date, not the announcement.** Exact announcement times weren't in the data. The day +2 results address this, but intraday timing isn't tested.
- **No trading costs, and no check on whether the stocks could be shorted.** The sell result in particular would be harder to capture in practice.
- **Survivorship.** The ASX 200 list is today's, so companies that dropped out of the index since 2023 are treated as small caps.
- **Role isn't in the data.** I couldn't split CEOs and chairs from non-executive directors. The literature suggests this matters (for example, Cohen, Malloy and Pomorski, 2012, separate routine from opportunistic insiders).

## What I learned

- **Data work is most of the job.** Collecting and cleaning the trades (date formats, duplicates, joint holdings, delisted stocks) took most of the seven sessions. A random check against the original ASX filings was what made me trust the data.
- **A result isn't a result until it survives scrutiny.** The robustness checks changed how I'd describe the findings. The week-after-buys result is solid. The sell result depends partly on the model.
- **Tools:** Python (pandas, statsmodels, scipy, matplotlib), web scraping, and Git/GitHub for version control.

*Code, data and full results: [github.com/FinnRhodes/asx-director-trades](https://github.com/FinnRhodes/asx-director-trades). Run the scripts in `src/` in session order to reproduce every number here.*

**References:** Boehmer, Musumeci and Poulsen (1991), *Journal of Financial Economics*; Lakonishok and Lee (2001), *Review of Financial Studies*; Cohen, Malloy and Pomorski (2012), *Journal of Finance*.

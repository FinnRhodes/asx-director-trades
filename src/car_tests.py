"""
Session 6: add up abnormal returns into cumulative abnormal returns (CARs) and test
whether they're bigger than chance.

    python src/car_tests.py

For each event, CAR over a window = sum of its daily abnormal returns in that window.
For each group (e.g. ASX 200 buys), three tests of "the average CAR is zero":
  t-test    average CAR divided by its standard error (the textbook test)
  BMP test  same idea, but each event's CAR is first scaled by how volatile that stock
            normally is, so a few wild small caps can't dominate (Boehmer, Musumeci
            and Poulsen, 1991)
  sign test is the share of positive CARs different from 50%? (ignores size, so
            outliers can't drive it)

Reads   data/abnormal_returns.csv, data/event_params.csv
Writes  results/car_tests.csv   one row per group x window x model
        results/caar_daily.csv  average AR and running CAR by day, for the charts in session 8
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
RESULTS.mkdir(exist_ok=True)

WINDOWS = {"[-5,-1]": (-5, -1), "[0,+1]": (0, 1), "[0,+5]": (0, 5),
           "[0,+10]": (0, 10), "[0,+20]": (0, 20), "[-5,+20]": (-5, 20)}
MODELS = {"ar_mm": "market model", "ar_ma": "market-adjusted"}

ar = pd.read_csv(DATA / "abnormal_returns.csv")
params = pd.read_csv(DATA / "event_params.csv")
params["clean"] = params["clean"].astype(str).eq("True")
ar = ar.merge(params[["event_id", "side", "in_asx200", "sigma"]], on="event_id")
# Small caps include Yahoo price errors and suspended stocks (session 5 flags), so the
# all-stock groups use clean events only. ASX 200 groups keep every event: their flagged
# moves were real news, and session 7 reruns them clean-only as a check.

GROUPS = {
    "ASX 200 buys": (params.in_asx200 == True) & (params.side == "buy"),
    "ASX 200 sells": (params.in_asx200 == True) & (params.side == "sell"),
    "All clean buys": params.clean & (params.side == "buy"),
    "All clean sells": params.clean & (params.side == "sell"),
}


def event_cars(col, lo, hi):
    """CAR per event over [lo, hi]. Only events with that whole window in the data;
    a day with no price (trading halt) is skipped rather than counted as zero."""
    w = ar[ar.rel_day.between(lo, hi)]
    days = w.groupby("event_id").rel_day.nunique()
    full = days[days == hi - lo + 1].index
    w = w[w.event_id.isin(full)]
    out = w.groupby("event_id").agg(car=(col, lambda s: s.sum(min_count=1)),
                                    n_days=(col, "count"), sigma=("sigma", "first"))
    return out.dropna(subset=["car"])


rows = []
for col, model in MODELS.items():
    for wname, (lo, hi) in WINDOWS.items():
        cars = event_cars(col, lo, hi)
        for gname, mask in GROUPS.items():
            c = cars[cars.index.isin(params.event_id[mask])]
            n = len(c)
            mean, sd = c.car.mean(), c.car.std(ddof=1)
            t = mean / (sd / np.sqrt(n))
            scar = c.car / (c.sigma * np.sqrt(c.n_days))      # BMP: scale by normal volatility
            scar = scar[np.isfinite(scar)]                     # a stock that never moved has sigma 0
            t_bmp = scar.mean() / (scar.std(ddof=1) / np.sqrt(len(scar)))
            pos = int((c.car > 0).sum())
            rows.append({
                "group": gname, "window": wname, "model": model, "n": n,
                "mean_car_pct": mean * 100, "median_car_pct": c.car.median() * 100,
                "t_stat": t, "p_t": 2 * stats.t.sf(abs(t), n - 1),
                "t_bmp": t_bmp, "p_bmp": 2 * stats.t.sf(abs(t_bmp), len(scar) - 1),
                "pct_positive": pos / n * 100,
                "p_sign": stats.binomtest(pos, n, 0.5).pvalue,
            })

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "car_tests.csv", index=False)

# Daily average AR and running CAR (complete-window events only, market model)
full_ids = event_cars("ar_mm", -5, 20).index
d = ar[ar.event_id.isin(full_ids)]
daily = []
for gname, mask in GROUPS.items():
    g = d[d.event_id.isin(params.event_id[mask])]
    a = g.groupby("rel_day").agg(aar_mm=("ar_mm", "mean"), aar_ma=("ar_ma", "mean"), n=("event_id", "nunique"))
    a["caar_mm"], a["caar_ma"] = a.aar_mm.cumsum(), a.aar_ma.cumsum()
    a.insert(0, "group", gname)
    daily.append(a.reset_index())
pd.concat(daily).to_csv(RESULTS / "caar_daily.csv", index=False)


# Summary
def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


show = res[(res.model == "market model") & res.group.str.startswith("ASX 200")]
print("ASX 200, market model: average CAR (%) with t-test, BMP test and % positive")
print("* p<0.10  ** p<0.05  *** p<0.01\n")
for gname in ["ASX 200 buys", "ASX 200 sells"]:
    print(gname)
    for _, r in show[show.group == gname].iterrows():
        print(f"  {r.window:>9}  n={r.n:<4} CAR {r.mean_car_pct:+6.2f}%  "
              f"t {r.t_stat:+5.2f}{stars(r.p_t):<3}  BMP {r.t_bmp:+5.2f}{stars(r.p_bmp):<3}  "
              f"positive {r.pct_positive:4.1f}%{stars(r.p_sign)}")
    print()
print("Full table (all groups, both models): results/car_tests.csv")
print("Daily averages for charts: results/caar_daily.csv")

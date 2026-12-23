"""
Session 7: does the session 6 result survive scrutiny?

    python src/robustness.py

Reruns the CAR tests on different cuts of the sample. Each check changes one thing
from the main result (all ASX 200 events, market model):

  Main result               all ASX 200 events
  No overlaps               drop an event if the same company had another event in the
                            28 trading days before it (their windows would overlap)
  Clean only                drop session 5 flags (thin trading, moves over 50%)
  No serial traders         drop events involving a director with 4+ same-side events
                            (e.g. WiseTech's founders selling on a schedule)
  Verified only             drop the 2 events not matched to an ASX notice
  No mixed signals          drop events where directors bought and sold within 7 days
  One director / several    did one director trade, or several together?
  Small / big trades        below / above the median dollar value for that side
  2023-24 / 2025-26         split by time
  Small caps (clean)        clean events outside the ASX 200, for comparison

Clustering: trades on the same days share the same market news, so ordinary t-tests
can overstate certainty. "t (clustered)" lets CARs in the same calendar month be
correlated (cluster-robust standard errors). If a result keeps its stars under that
test, it isn't just a few busy months.

Reads   data/abnormal_returns.csv, data/event_params.csv, data/events.csv,
        data/trades_clean.csv, data/verify_sample.csv
Writes  results/robustness.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
RESULTS.mkdir(exist_ok=True)

WINDOWS = {"[0,+5]": (0, 5), "[0,+10]": (0, 10), "[0,+20]": (0, 20)}
MODELS = {"ar_mm": "market model", "ar_ma": "market-adjusted"}
OVERLAP_DAYS = 28      # trading days: covers the -5 to +20 window plus a buffer
SERIAL_MIN = 4         # same director, same company, same side, this many events

ar = pd.read_csv(DATA / "abnormal_returns.csv")
params = pd.read_csv(DATA / "event_params.csv")
params["clean"] = params["clean"].astype(str).eq("True")
events = pd.read_csv(DATA / "events.csv", parse_dates=["event_date"])
trades = pd.read_csv(DATA / "trades_clean.csv")
verify = pd.read_csv(DATA / "verify_sample.csv")

ev = params[["event_id", "sigma", "clean"]].merge(
    events[["event_id", "ticker", "side", "event_date", "n_directors", "total_value",
            "in_asx200", "mixed_signal"]], on="event_id")
ev["in_asx200"] = ev.in_asx200.astype(str).eq("True")
ev["mixed_signal"] = ev.mixed_signal.astype(str).eq("True")

# --- Flags for each check -------------------------------------------------------
# Overlap: another event for the same company in the previous 28 trading days
days = pd.Index(sorted(ar.date.unique()))
ev["day_no"] = days.searchsorted(ev.event_date.dt.strftime("%Y-%m-%d"))
all_ev = events.copy()
all_ev["day_no"] = days.searchsorted(all_ev.event_date.dt.strftime("%Y-%m-%d"))
def overlaps(row):
    same = all_ev[(all_ev.ticker == row.ticker) & (all_ev.event_id != row.event_id)]
    gap = row.day_no - same.day_no
    return bool(((gap > 0) & (gap <= OVERLAP_DAYS)).any())
ev["overlap"] = ev.apply(overlaps, axis=1)

# Serial traders: directors with SERIAL_MIN+ same-side events in one company
t = trades[trades.event_id.notna()]
counts = t.groupby(["director", "ticker", "side"]).event_id.nunique()
serial = counts[counts >= SERIAL_MIN].reset_index()[["director", "ticker", "side"]]
serial_ids = t.merge(serial, on=["director", "ticker", "side"]).event_id.unique()
ev["serial"] = ev.event_id.isin(serial_ids)

unverified = verify[verify.trade_matches_notice == "Not found"].event_id
ev["unverified"] = ev.event_id.isin(unverified)
ev["several_directors"] = ev.n_directors > 1
ev["big"] = ev.total_value > ev.groupby("side").total_value.transform("median")
ev["late"] = ev.event_date.dt.year >= 2025
ev["month"] = ev.event_date.dt.to_period("M").astype(str)

a2 = ev.in_asx200
CHECKS = {
    "Main result":         a2,
    "No overlaps":         a2 & ~ev.overlap,
    "Clean only":          a2 & ev.clean,
    "No serial traders":   a2 & ~ev.serial,
    "Verified only":       a2 & ~ev.unverified,
    "No mixed signals":    a2 & ~ev.mixed_signal,
    "One director":        a2 & ~ev.several_directors,
    "Several directors":   a2 & ev.several_directors,
    "Small trades":        a2 & ~ev.big,
    "Big trades":          a2 & ev.big,
    "2023-24":             a2 & ~ev.late,
    "2025-26":             a2 & ev.late,
    "All filters at once": a2 & ~ev.overlap & ev.clean & ~ev.serial & ~ev.unverified & ~ev.mixed_signal,
    "Small caps (clean)":  ~a2 & ev.clean,
}


# --- CARs -----------------------------------------------------------------------
def cars(col, lo, hi):
    w = ar[ar.rel_day.between(lo, hi)]
    n = w.groupby("event_id").rel_day.nunique()
    w = w[w.event_id.isin(n[n == hi - lo + 1].index)]
    out = w.groupby("event_id")[col].agg(car=lambda s: s.sum(min_count=1), n_days="count")
    return out.dropna(subset=["car"])


def test(c):
    n = len(c)
    if n < 10:
        return None
    mean, sd = c.car.mean(), c.car.std(ddof=1)
    t = mean / (sd / np.sqrt(n))
    scar = (c.car / (c.sigma * np.sqrt(c.n_days)))
    scar = scar[np.isfinite(scar)]
    t_bmp = scar.mean() / (scar.std(ddof=1) / np.sqrt(len(scar)))
    fit = sm.OLS(c.car.values, np.ones(n)).fit(cov_type="cluster", cov_kwds={"groups": c.month.values})
    pos = int((c.car > 0).sum())
    return {"n": n, "months": c.month.nunique(), "mean_car_pct": mean * 100,
            "median_car_pct": c.car.median() * 100,
            "t_stat": t, "p_t": 2 * stats.t.sf(abs(t), n - 1),
            "t_bmp": t_bmp, "p_bmp": 2 * stats.t.sf(abs(t_bmp), len(scar) - 1),
            "t_cluster": fit.tvalues[0], "p_cluster": fit.pvalues[0],
            "pct_positive": pos / n * 100, "p_sign": stats.binomtest(pos, n, 0.5).pvalue}


rows = []
for col, model in MODELS.items():
    for wname, (lo, hi) in WINDOWS.items():
        c_all = cars(col, lo, hi).join(ev.set_index("event_id"), how="inner")
        for check, mask in CHECKS.items():
            ids = ev.event_id[mask]
            for side in ["buy", "sell"]:
                c = c_all[c_all.index.isin(ids) & (c_all.side == side)]
                r = test(c)
                if r:
                    rows.append({"check": check, "side": side, "window": wname, "model": model, **r})

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "robustness.csv", index=False)


# --- Summary --------------------------------------------------------------------
def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def cell(check, side, window, model="market model"):
    r = res[(res.check == check) & (res.side == side) & (res.window == window) & (res.model == model)]
    if r.empty:
        return f"{'(too few)':>24}"
    r = r.iloc[0]
    return f"{r.n:>4} {r.mean_car_pct:+6.2f}% {stars(r.p_t) or '-':>3}/{stars(r.p_cluster) or '-':<3}"


print(f"Overlapping events dropped: {int((a2 & ev.overlap).sum())} of {int(a2.sum())} ASX 200 events")
print(f"Serial-trader events: {int((a2 & ev.serial).sum())}   "
      f"({len(serial)} director/company/side combinations with {SERIAL_MIN}+ events)\n")
print("Market model. Each cell: n, average CAR, then stars for t-test / clustered t-test")
print("* p<0.10  ** p<0.05  *** p<0.01\n")
print(f"{'Check':<21}{'Buys [0,+5]':>24}{'Buys [0,+20]':>24}{'Sells [0,+20]':>24}")
for check in CHECKS:
    print(f"{check:<21}{cell(check, 'buy', '[0,+5]'):>24}{cell(check, 'buy', '[0,+20]'):>24}"
          f"{cell(check, 'sell', '[0,+20]'):>24}")
print("\nSame table, market-adjusted (stock minus index):\n")
print(f"{'Check':<21}{'Buys [0,+5]':>24}{'Buys [0,+20]':>24}{'Sells [0,+20]':>24}")
for check in ["Main result", "No overlaps", "Clean only", "No serial traders", "All filters at once"]:
    m = "market-adjusted"
    print(f"{check:<21}{cell(check, 'buy', '[0,+5]', m):>24}{cell(check, 'buy', '[0,+20]', m):>24}"
          f"{cell(check, 'sell', '[0,+20]', m):>24}")
print("\nFull table (every check, side, window, both models, all tests): results/robustness.csv")

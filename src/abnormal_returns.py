"""
Session 5: estimate each stock's normal relationship with the market, then measure
how far its return strayed from normal on each day around the event.

    python src/abnormal_returns.py

Market model, estimated over trading days -250 to -30 before each event:
    R_stock = alpha + beta * R_ASX200 + error
Abnormal return on each day from -5 to +20:
    AR (market model)    = R_stock - (alpha + beta * R_ASX200)
    AR (market-adjusted) = R_stock - R_ASX200          (robustness check: no beta needed)

Reads   data/returns_all.csv, data/events.csv, data/event_coverage.csv
Writes  data/event_params.csv      alpha, beta, fit and data checks for each event
        data/abnormal_returns.csv  one row per event per day (-5 to +20)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
INDEX = "^AXJO"
EST = (-250, -30)
WIN = (-5, 20)
MIN_EST_DAYS = 120

returns = pd.read_csv(DATA / "returns_all.csv", index_col=0, parse_dates=True)
events = pd.read_csv(DATA / "events.csv", parse_dates=["event_date"])
cov = pd.read_csv(DATA / "event_coverage.csv")
usable = events.merge(cov[["event_id", "usable"]], on="event_id")
usable = usable[usable.usable]

mkt = returns[INDEX]
days = returns.index
params, ar_rows = [], []

for _, e in usable.iterrows():
    r = returns[e.ticker]
    pos = days.searchsorted(e.event_date)

    # 1. Estimation window: fit the market model with ordinary least squares
    est = pd.DataFrame({"r": r.iloc[pos + EST[0]: pos + EST[1] + 1],
                        "m": mkt.iloc[pos + EST[0]: pos + EST[1] + 1]}).dropna()
    if len(est) < MIN_EST_DAYS:
        continue
    X = np.column_stack([np.ones(len(est)), est.m.values])
    (alpha, beta), *_ = np.linalg.lstsq(X, est.r.values, rcond=None)
    resid = est.r.values - X @ np.array([alpha, beta])
    sigma = resid.std(ddof=2)                                    # spread of normal-day errors
    r2 = 1 - resid.var() / est.r.var(ddof=0) if est.r.var() > 0 else np.nan

    # 2. Event window: abnormal returns day by day
    win = pd.DataFrame({"date": days[pos + WIN[0]: pos + WIN[1] + 1],
                        "ret": r.iloc[pos + WIN[0]: pos + WIN[1] + 1].values,
                        "mkt": mkt.iloc[pos + WIN[0]: pos + WIN[1] + 1].values})
    win["rel_day"] = np.arange(WIN[0], WIN[0] + len(win))
    win["ar_mm"] = win.ret - (alpha + beta * win.mkt)
    win["ar_ma"] = win.ret - win.mkt
    win["event_id"] = e.event_id
    ar_rows.append(win)

    params.append({
        "event_id": e.event_id, "ticker": e.ticker, "side": e.side, "in_asx200": e.in_asx200,
        "event_date": e.event_date.date(), "alpha": alpha, "beta": beta, "sigma": sigma, "r2": r2,
        "est_days": len(est),
        "zero_return_share": float((est.r == 0).mean()),        # high = thinly traded
        "max_abs_ret_window": float(win.ret.abs().max()),       # >0.5 usually means a data error
        "max_abs_ret_est": float(est.r.abs().max()),            # same check for the estimation window
    })

params = pd.DataFrame(params)
ar = pd.concat(ar_rows, ignore_index=True)[["event_id", "rel_day", "date", "ret", "mkt", "ar_mm", "ar_ma"]]
params["thin_trading"] = params.zero_return_share > 0.2
params["extreme_move"] = params.max_abs_ret_window > 0.5
params["extreme_move_est"] = params.max_abs_ret_est > 0.5        # a bad price here distorts alpha and beta
params["clean"] = ~(params.thin_trading | params.extreme_move | params.extreme_move_est)
params.to_csv(DATA / "event_params.csv", index=False)
ar.to_csv(DATA / "abnormal_returns.csv", index=False)

# Summary
a = params[params.in_asx200 == True]
print(f"Events modelled: {len(params)}  (ASX 200: {len(a)})")
print(f"ASX 200 betas: median {a.beta.median():.2f}, middle half {a.beta.quantile(.25):.2f} to {a.beta.quantile(.75):.2f}; "
      f"median R-squared {a.r2.median():.2f}")
for name, g in [("ASX 200", a), ("All", params)]:
    print(f"Flags ({name}): thin trading {g.thin_trading.sum()}, moves over 50% in the event window {g.extreme_move.sum()}, "
          f"in the estimation window {g.extreme_move_est.sum()}  ->  clean events {g.clean.sum()} of {len(g)}")

m = ar.merge(params[["event_id", "side", "in_asx200"]], on="event_id")
m = m[m.in_asx200 == True]
preview = m[m.rel_day.between(-2, 5)].pivot_table(index="rel_day", columns="side", values="ar_mm", aggfunc="mean") * 100
print("\nFirst look, ASX 200: average abnormal return by day (%, market model)")
print(preview.round(2).to_string())
print("\n(Session 6 adds these up into cumulative returns and tests whether they're bigger than chance.)")
print("Saved data/event_params.csv and data/abnormal_returns.csv")

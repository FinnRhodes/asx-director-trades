"""
Session 8: charts for the write-up.

    python src/make_charts.py

Writes three PNGs to figures/:
  fig1_caar.png         average cumulative abnormal return, day -5 to +20, buys vs sells
  fig2_directors.png    buys by one director vs several directors together
  fig3_robustness.png   the main results under every robustness check, with 95% ranges

Reads data/abnormal_returns.csv, data/event_params.csv, data/events.csv, results/robustness.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"          # buys, sells (validated categorical slots 1-2)
AQUA = "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

ar = pd.read_csv(DATA / "abnormal_returns.csv")
params = pd.read_csv(DATA / "event_params.csv")
events = pd.read_csv(DATA / "events.csv")
ev = params[["event_id", "side", "in_asx200"]].merge(events[["event_id", "n_directors"]], on="event_id")
ev["in_asx200"] = ev.in_asx200.astype(str).eq("True")

# Events with the whole -5 to +20 window, so every day averages the same events
n_days = ar.groupby("event_id").rel_day.nunique()
full = n_days[n_days == 26].index
cum = (ar[ar.event_id.isin(full)].pivot(index="event_id", columns="rel_day", values="ar_mm")
       .fillna(0).cumsum(axis=1))                      # running CAR per event (halt days count as 0)


def caar(ids):
    c = cum.loc[cum.index.intersection(ids)]
    m = c.mean()
    se = c.std(ddof=1) / np.sqrt(len(c))
    return m * 100, (m - 1.96 * se) * 100, (m + 1.96 * se) * 100, len(c)


def style_event_axes(ax):
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(0, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.set_xlim(-5, 20)
    ax.set_xticks([-5, 0, 5, 10, 15, 20])
    ax.set_xlabel("Trading days relative to the director's trade (day 0)")
    ax.set_ylabel("Average cumulative abnormal return (%)")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0%")


def line(ax, ids, color, label):
    m, lo, hi, n = caar(ids)
    ax.fill_between(m.index, lo, hi, color=color, alpha=0.12, linewidth=0)
    ax.plot(m.index, m, color=color, linewidth=2)
    after = m.loc[20] - m.loc[-1]                        # CAR from day 0 to +20
    ax.annotate(f"{label} (n={n})\n{after:+.1f}% from day 0 to +20", (20, m.iloc[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=INK, fontsize=9)


# --- Figure 1: buys vs sells ----------------------------------------------------------
a200 = ev[ev.in_asx200]
fig, ax = plt.subplots(figsize=(8, 4.4))
line(ax, a200.event_id[a200.side == "buy"], BLUE, "Buys")
line(ax, a200.event_id[a200.side == "sell"], ORANGE, "Sells")
style_event_axes(ax)
ax.set_title("Directors buy after falls and sell after rises, and the market follows", pad=24)
ax.text(0, 1.02, "Market model. Shaded bands are 95% confidence ranges. ASX 200 on-market trades, 2023-2026",
        transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
fig.savefig(FIG / "fig1_caar.png")
plt.close(fig)

# --- Figure 2: one director vs several (buys) --------------------------------------
buys = a200[a200.side == "buy"]
fig, ax = plt.subplots(figsize=(8, 4.4))
line(ax, buys.event_id[buys.n_directors == 1], BLUE, "One director")
line(ax, buys.event_id[buys.n_directors > 1], AQUA, "Several directors")
style_event_axes(ax)
ax.set_title("Buys are a stronger signal when several directors buy together", pad=24)
ax.text(0, 1.02, "ASX 200 director buys, market model. Several = 2+ directors buying within 7 days. "
        "Shaded bands are 95% ranges",
        transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
fig.savefig(FIG / "fig2_directors.png")
plt.close(fig)

# --- Figure 3: robustness dot plot ---------------------------------------------------
rob = pd.read_csv(RESULTS / "robustness.csv")
rob = rob[rob.model == "market model"]
order = ["Main result", "No overlaps", "Clean only", "No serial traders", "Verified only",
         "No mixed signals", "All filters at once", "One director", "Several directors",
         "Small trades", "Big trades", "2023-24", "2025-26"]
panels = [("buy", "[0,+5]", BLUE, "Buys: CAR in the week after (days 0 to +5)"),
          ("sell", "[0,+20]", ORANGE, "Sells: CAR in the month after (days 0 to +20)")]
fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
for ax, (side, window, color, title) in zip(axes, panels):
    r = rob[(rob.side == side) & (rob.window == window)].set_index("check").reindex(order)
    se = (r.mean_car_pct / r.t_cluster).abs()          # clustered standard error
    y = np.arange(len(order))[::-1]
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.hlines(y, r.mean_car_pct - 1.96 * se, r.mean_car_pct + 1.96 * se, color=color, linewidth=2)
    ax.scatter(r.mean_car_pct, y, s=46, color=color, edgecolor="white", linewidth=1.5, zorder=3)
    for yi, (check, row) in zip(y, r.iterrows()):
        ax.annotate(f"{row.mean_car_pct:+.2f}%  n={int(row.n)}", (row.mean_car_pct + 1.96 * se[check], yi),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
    ax.axhline(y[0] - 0.5, color=GRID, linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=10.5)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+g}%" if v else "0%")
    lo = min(0, (r.mean_car_pct - 1.96 * se).min())
    hi = max(0, (r.mean_car_pct + 1.96 * se).max())
    ax.set_xlim(lo - 0.3, hi + (hi - lo) * 0.45)
for lbl in axes[0].get_yticklabels():
    if lbl.get_text() == "Main result":
        lbl.set_fontweight("bold")
fig.suptitle("The results hold when the sample changes", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "ASX 200, market model. Lines are 95% ranges using standard errors clustered by month; "
         "a line that doesn't cross 0 is significant at 5%.", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.96))
fig.savefig(FIG / "fig3_robustness.png")
plt.close(fig)

print("Saved figures/fig1_caar.png, fig2_directors.png, fig3_robustness.png")

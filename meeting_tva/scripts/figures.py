"""TVA meeting figures (16:9 slides) from the CSV tables of analysis.py and the aligned data. Writes meeting_tva/figures/*.png (200 dpi).
Colors: TVA dark blue, GNN red (as in the paper), LSTM orange, NWM gray dashed, persistence light gray dotted.
Run: python meeting_tva/scripts/figures.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "section3"))
RES, FIG = REPO / "meeting_tva/results", REPO / "meeting_tva/figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.7,
                     "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 10, "savefig.dpi": 200, "figure.facecolor": "white"})
C = {"TVA": "#1F3A5F", "GNN": "#C62828", "LSTM": "#E08A1E", "NWM": "#7A7A7A", "PERSIST": "#B5B5B5", "Blend": "#2E7D32",
     "GNN_tvarain": "#8E24AA", "GNN_obsrain": "#C62828", "GNN_unseen": "#C62828"}
LS = {"TVA": "-", "GNN": "-", "LSTM": "-", "NWM": "--", "PERSIST": ":"}
LAB = {"TVA": "TVA forecast", "GNN": "Our GNN", "LSTM": "LSTM", "NWM": "NWM", "PERSIST": "Persistence"}
WINS = [(1, 1), (1, 3), (3, 5), (5, 10)]


def shade_days(ax):
    for a, b, c in ((0.25, 1, "#F6F6F6"), (3, 5, "#F6F6F6")):
        ax.axvspan(a, b, color=c, lw=0, zorder=0)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


r1 = pd.read_csv(RES / "r1_skill_by_lead.csv")
r2 = pd.read_csv(RES / "r2_diff_vs_tva_by_lead.csv")
n = int(r1.n.iloc[0])

# ---- f1: skill by lead and the difference to TVA -----------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw=dict(wspace=0.25))
ax = axes[0]
shade_days(ax)
for m in ("PERSIST", "NWM", "LSTM", "TVA", "GNN"):
    d = r1[r1.model == m]
    ax.plot(d.lead_h / 24, d.median_nse, LS[m], color=C[m], lw=2.6 if m in ("TVA", "GNN") else 1.6, label=LAB[m])
ax.set_ylim(-0.4, 1.0)
ax.set_xlim(0.25, 10)
ax.set_xticks(range(1, 11))
ax.set_xlabel("Lead time (days)")
ax.set_ylabel("Median NSE")
ax.set_title(f"Skill at {n} TVA headwater gauges, 2020–2025")
ax.legend(loc="upper right", ncol=1)
ax = axes[1]
shade_days(ax)
d = r2[r2.model == "GNN"]
ax.axhline(0, color="black", lw=0.9)
ax.fill_between(d.lead_h / 24, d.ci5, d.ci95, color=C["GNN"], alpha=0.18, lw=0)
ax.plot(d.lead_h / 24, d.mean_diff_vs_tva, color=C["GNN"], lw=2.4)
ax.set_xlim(0.25, 10)
ax.set_xticks(range(1, 11))
ax.set_xlabel("Lead time (days)")
ax.set_ylabel("NSE difference, GNN minus TVA")
ax.set_title("Where each forecast is better")
ax.text(0.35, 0.21, "GNN better", color=C["GNN"], fontsize=10.5, fontweight="bold")
ax.text(0.35, -0.065, "TVA better", color=C["TVA"], fontsize=10.5, fontweight="bold")
ax.set_ylim(-0.1, 0.25)
ax2 = ax.twinx()
ax2.plot(d.lead_h / 24, d.pct_gauges_better, color="#555555", lw=1.2, ls=":")
ax2.set_ylim(0, 100)
ax2.set_ylabel("% of gauges where GNN is better (dotted)", color="#555555")
ax2.spines["right"].set_visible(True)
ax2.grid(False)
save(fig, "f1_skill_by_lead")

# ---- f2: map of the gauge-by-gauge difference, four lead windows ----------------------------------------------------------------------
import geopandas as gpd  # noqa: E402
from common import INPUTS  # noqa: E402

pg = pd.read_csv(RES / "r4_per_gauge.csv")
outline = gpd.read_file(INPUTS["huc2"]).to_crs("EPSG:4326")
states = gpd.read_file(INPUTS["states"]).to_crs("EPSG:4326")
x0, y0, x1, y1 = outline.total_bounds
fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.2), gridspec_kw=dict(wspace=0.04, hspace=0.18))
norm = matplotlib.colors.TwoSlopeNorm(vcenter=0, vmin=-0.2, vmax=0.2)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("tg", [C["TVA"], "#9FB3CC", "#F2F2F2", "#E9A3A3", C["GNN"]])
for ax, w in zip(axes.ravel(), ("day 1", "days 2-3", "days 4-5", "days 6-10")):
    states.boundary.plot(ax=ax, color="#C8C8C8", lw=0.5)
    outline.boundary.plot(ax=ax, color="#555555", lw=1.0)
    dd = pg[f"{w}|GNN"] - pg[f"{w}|TVA"]
    sc = ax.scatter(pg.lon, pg.lat, c=dd.clip(-0.2, 0.2), cmap=cmap, norm=norm, s=46, edgecolor="black", linewidth=0.5, zorder=3)
    ax.set_xlim(x0 - 0.2, x1 + 0.2)
    ax.set_ylim(y0 - 0.2, y1 + 0.2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#999999")
    ax.set_title(f"{w.capitalize()}: GNN better at {(dd > 0).sum()} of {len(dd)} gauges", fontsize=11)
cb = fig.colorbar(sc, ax=axes, orientation="horizontal", fraction=0.04, pad=0.04, aspect=45)
cb.set_label("NSE difference, GNN minus TVA (red: GNN better, blue: TVA better)")
save(fig, "f2_gauge_map")

# ---- f3: weather: rain forecast quality and wet vs dry ---------------------------------------------------------------------------------
r9 = pd.read_csv(RES / "r9_rain_forecast_quality.csv")
r10 = pd.read_csv(RES / "r10_wet_dry.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), gridspec_kw=dict(wspace=0.28))
ax = axes[0]
for src, col in (("TVA forecast rain", C["TVA"]), ("GEFS rain", C["GNN"])):
    d = r9[(r9.source == src) & (r9.day <= 5)]
    ax.plot(d.day, d.heavy_ratio * 100, "o-", color=col, lw=2.2, label=f"{src} (used by {'TVA' if 'TVA' in src else 'our GNN'})")
ax.set_xticks(range(1, 6))
ax.set_xlabel("Forecast day")
ax.set_ylabel("% of observed rain forecast\non heavy-rain days (≥ 25 mm/day)")
ax.set_ylim(0, 100)
ax.set_title("Rain forecasts on heavy-rain days")
ax.legend(loc="upper right")
ax = axes[1]
x = np.arange(4)
for k, (wx, col, off) in enumerate((("wet", C["TVA"], -0.18), ("dry", C["GNN"], 0.18))):
    d = r10[r10.weather.str.startswith(wx)]
    ax.bar(x + off, (1 - d.median_mse_ratio_GNN_over_TVA) * 100, width=0.34, color=col,
           label="Wet: 25 mm or more rain in the next 3 days" if wx == "wet" else "Dry: less than 5 mm in the next 3 days")
ax.axhline(0, color="black", lw=0.9)
ax.set_xticks(x)
ax.set_xticklabels(["Day 1", "Days 2–3", "Days 4–5", "Days 6–10"])
ax.set_ylabel("Error reduction of GNN vs TVA (%)\n(positive: GNN smaller error)")
ax.set_title("Wet versus dry weather after the issue")
ax.set_ylim(-15, 55)
ax.legend(loc="upper left", fontsize=9.5)
save(fig, "f3_weather")

# ---- f4: high flows and floods ------------------------------------------------------------------------------------------------------------
r6 = pd.read_csv(RES / "r6_threshold_skill.csv")
r5 = pd.read_csv(RES / "r5_flow_classes.csv")
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), gridspec_kw=dict(wspace=0.32))
for ax, tag, title in ((axes[0], "90th", "High flow (above 90th percentile)"), (axes[1], "99th", "Flood flow (above 99th percentile)")):
    d = r6[(r6.threshold == tag) & (r6.lead_h <= 120)]
    for m in ("NWM", "LSTM", "TVA", "GNN"):
        ax.plot(d.lead_h / 24, d[f"csi_{m}"], LS[m], color=C[m], lw=2.4 if m in ("TVA", "GNN") else 1.4, label=LAB[m])
    ax.set_xlabel("Lead time (days)")
    ax.set_ylabel("Critical success index")
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0.25, 5)
    ax.set_ylim(0, 1 if tag == "90th" else 0.8)
axes[0].legend(loc="upper right")
ax = axes[2]
d = r5[r5.flow_class == "flood (> 99th)"]
x = np.arange(4)
for m, off in (("TVA", -0.18), ("GNN", 0.18)):
    ax.bar(x + off, d[f"rel_bias_{m}"] * 100, width=0.34, color=C[m], label=LAB[m])
ax.axhline(0, color="black", lw=0.9)
ax.set_xticks(x)
ax.set_xticklabels(["1", "2–3", "4–5", "6–10"])
ax.set_xlabel("Forecast days")
ax.set_ylabel("Volume bias at flood flows (%)")
ax.set_title("Both under-forecast floods", fontsize=11)
ax.legend(loc="lower left")
save(fig, "f4_floods")

# ---- f5: season ---------------------------------------------------------------------------------------------------------------------------
r8 = pd.read_csv(RES / "r8_season.csv")
fig, ax = plt.subplots(figsize=(8.5, 4.2))
x = np.arange(4)
for k, (s, col) in enumerate((("cool", C["TVA"]), ("warm", "#D4A017"))):
    d = r8[r8.season.str.startswith(s)]
    off = -0.18 if k == 0 else 0.18
    ax.bar(x + off, d.GNN_minus_TVA, width=0.34, color=col, label=d.season.iloc[0])
    ax.errorbar(x + off, d.GNN_minus_TVA, yerr=[d.GNN_minus_TVA - d.ci5, d.ci95 - d.GNN_minus_TVA], fmt="none", ecolor="black", lw=1, capsize=3)
ax.axhline(0, color="black", lw=0.9)
ax.set_xticks(x)
ax.set_xticklabels(["Day 1", "Days 2–3", "Days 4–5", "Days 6–10"])
ax.set_ylabel("NSE difference, GNN minus TVA")
ax.set_title("By season (90% bootstrap intervals)")
ax.legend(loc="upper left")
save(fig, "f5_season")

# ---- f6: the rain experiments --------------------------------------------------------------------------------------------------------------
r11 = pd.read_csv(RES / "r11_extra_runs.csv")
fig, ax = plt.subplots(figsize=(9.5, 4.6))
shade_days(ax)
base = r11[r11.series == r11.series.iloc[0]]
ax.plot(base.lead_h / 24, base.median_nse_TVA, color=C["TVA"], lw=2.6, label="TVA forecast")
ax.plot(base.lead_h / 24, base.median_nse_GNN, color=C["GNN"], lw=2.6, label="Our GNN (GEFS rain)")
STY = {"GNN_tvagefs": ("Our GNN, TVA's rain to day 3 then GEFS", C["GNN_tvarain"], "-"), "GNN_obsrain": ("Our GNN with observed rain (upper bound)", C["GNN"], ":"),
       "GNN_unseen": ("Our GNN at a gauge it never saw", C["GNN"], "--")}
for s, (lab, col, ls) in STY.items():
    d = r11[r11.series == s]
    if len(d):
        ax.plot(d.lead_h / 24, d[f"median_nse_{s}"], ls, color=col, lw=2.0, label=lab)
ax.set_xlim(0.25, 10)
ax.set_xticks(range(1, 11))
ax.set_ylim(-0.2, 1.0)
ax.set_xlabel("Lead time (days)")
ax.set_ylabel("Median NSE")
ax.set_title("What limits our forecast: the rain")
ax.legend(loc="upper right", fontsize=9.5)
save(fig, "f6_rain_experiments")

# ---- f7: blend ----------------------------------------------------------------------------------------------------------------------------
r12 = pd.read_csv(RES / "r12_blend.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw=dict(wspace=0.25, width_ratios=[1.6, 1]))
ax = axes[0]
shade_days(ax)
for k, lab in (("TVA", "TVA forecast"), ("GNN", "Our GNN"), ("Blend", "Blend of the two")):
    ax.plot(r12.lead_h / 24, r12[f"median_nse_{k}"], color=C[k], lw=2.6 if k == "Blend" else 2.0, label=lab)
ax.set_xlim(0.25, 10)
ax.set_xticks(range(1, 11))
ax.set_ylim(-0.2, 1.0)
ax.set_xlabel("Lead time (days)")
ax.set_ylabel("Median NSE, 2023–2025 (not used for fitting)")
ax.set_title("Combining TVA and GNN forecasts")
ax.legend(loc="upper right")
ax = axes[1]
ax.plot(r12.lead_h / 24, r12.weight_GNN, color=C["Blend"], lw=2.2)
ax.set_xlim(0.25, 10)
ax.set_xticks(range(1, 11))
ax.set_ylim(0, 1.05)
ax.set_xlabel("Lead time (days)")
ax.set_ylabel("Weight on GNN (fitted on 2020–2022)")
ax.set_title("Blend weight")
save(fig, "f7_blend")

# ---- f8: one large event, forecasts issued 1 and 3 days before -----------------------------------------------------------------------------
z = np.load("/data/tva_data/models/tva_meeting/aligned.npz", allow_pickle=True)
ev = pd.read_csv(RES / "r7_flood_events.csv", parse_dates=["peak_time"])
top = ev[ev.days_before == 1].sort_values("peak_obs", ascending=False).iloc[0]  # rule: the largest observed flood among the gauges
g = list(z["stations"].astype(str)).index(top.station)
it = pd.DatetimeIndex(z["issue_time"])
obs = z["truth"][:, :4, g].ravel()
tt = (it.values[:, None] + (np.arange(4) * 6).astype("timedelta64[h]")[None]).ravel()
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, d in zip(axes, (3, 1)):
    issue = (top.peak_time - pd.Timedelta(days=d)).normalize()
    i = it.get_indexer([issue])[0]
    valid = issue + pd.to_timedelta(np.arange(40) * 6, unit="h")
    sel = (tt >= np.datetime64(issue - pd.Timedelta(days=3))) & (tt <= np.datetime64(valid[-1]))
    ax.plot(pd.DatetimeIndex(tt[sel]), obs[sel], "o", color="black", ms=3, label="Observed", zorder=4)
    for m in ("NWM", "LSTM", "TVA", "GNN"):
        ax.plot(valid, z[m][i, :, g], LS[m], color=C[m], lw=2.4 if m in ("TVA", "GNN") else 1.3, label=LAB[m])
    ax.axvline(issue, color="#777777", lw=1, ls=":")
    ax.set_title(f"Issued {d} day{'s' if d > 1 else ''} before the peak ({issue:%d %b %Y})", fontsize=11)
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
axes[0].set_ylabel("Discharge (m³/s)")
axes[1].legend(loc="upper right")
fig.suptitle(f"Largest flood at the {n} gauges: {top.station}, peak {top.peak_obs:,.0f} m³/s", x=0.01, ha="left", fontweight="bold", fontsize=12)
save(fig, "f8_event")
print("figures written:", sorted(p.name for p in FIG.glob("*.png")))

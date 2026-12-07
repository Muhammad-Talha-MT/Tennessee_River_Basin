"""TVA meeting figures, second set (run after figures.py; replaces f1, f2, f3, f5, f6 and adds g0-g4, p1-p3). Lead-hour detail, a zoom on the
first 72 hours where lines overlap, the study-area map in the style of the paper's basin-attribute figure, and visual plan / data-request charts.
Every number comes from meeting_tva/results/*.csv. Run: python meeting_tva/scripts/figures2.py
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
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.7,
                     "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 10, "savefig.dpi": 200, "figure.facecolor": "white"})
C = {"TVA": "#1F3A5F", "GNN": "#C62828", "LSTM": "#E08A1E", "NWM": "#7A7A7A", "PERSIST": "#B5B5B5", "Blend": "#2E7D32", "TVARAIN": "#8E24AA"}
LS = {"TVA": "-", "GNN": "-", "LSTM": "-", "NWM": "--", "PERSIST": ":"}
LAB = {"TVA": "TVA forecast", "GNN": "Our GNN", "LSTM": "LSTM", "NWM": "NWM", "PERSIST": "Persistence"}
r1 = pd.read_csv(RES / "r1_skill_by_lead.csv")
r2 = pd.read_csv(RES / "r2_diff_vs_tva_by_lead.csv")
n = int(r1.n.iloc[0])
f2 = lambda x: f"{x:.2f}"  # noqa: E731


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def full_and_zoom(series, title, ylab="Median NSE", ylim=(-0.4, 1.0), zlim=(0.3, 1.0), legend_loc="upper right"):
    """Left: 6-240 h in days. Right: the first 72 h in hours with a marker at every 6-hour lead, where the lines overlap."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), gridspec_kw=dict(wspace=0.18, width_ratios=[1.35, 1]))
    for ax, zoom in zip(axes, (False, True)):
        if not zoom:
            ax.axvspan(0.25, 3, color="#F3F3F3", lw=0, zorder=0)
        for lab, x, y, col, ls, lw in series:
            if zoom:
                sel = x <= 72
                ax.plot(x[sel], y[sel], ls, color=col, lw=lw, marker="o", ms=3.5 if lw > 2 else 2.5, label=lab)
            else:
                ax.plot(x / 24, y, ls, color=col, lw=lw, label=lab)
        if zoom:
            ax.set_xlim(3, 75)
            ax.set_xticks(range(6, 73, 6))
            ax.set_ylim(*zlim)
            ax.set_xlabel("Lead time (hours)")
            ax.set_title("First 72 hours, every 6-hour step", fontsize=11)
        else:
            ax.set_xlim(0.25, 10)
            ax.set_xticks(range(1, 11))
            ax.set_ylim(*ylim)
            ax.set_xlabel("Lead time (days)")
            ax.set_ylabel(ylab)
            ax.set_title(title)
            ax.text(1.6, ylim[0] + 0.04, "zoomed at right", color="#777777", fontsize=9, ha="center")
    axes[0].legend(loc=legend_loc, fontsize=9.5)
    return fig


# ---- f1: skill by lead with zoom ---------------------------------------------------------------------------------------------------------
ser = []
for m in ("PERSIST", "NWM", "LSTM", "TVA", "GNN"):
    d = r1[r1.model == m]
    ser.append((LAB[m], d.lead_h.to_numpy(), d.median_nse.to_numpy(), C[m], LS[m], 2.6 if m in ("TVA", "GNN") else 1.5))
save(full_and_zoom(ser, f"Skill at {n} TVA headwater gauges, 2020–2025"), "f1_skill_by_lead")

# ---- f1b: difference at every lead ---------------------------------------------------------------------------------------------------------
d = r2[r2.model == "GNN"]
fig, ax = plt.subplots(figsize=(12.8, 4.4))
col = np.where(d.ci5 > 0, C["GNN"], np.where(d.ci95 < 0, C["TVA"], "#BBBBBB"))
ax.bar(d.lead_h, d.mean_diff_vs_tva, width=4.6, color=col)
ax.errorbar(d.lead_h, d.mean_diff_vs_tva, yerr=[d.mean_diff_vs_tva - d.ci5, d.ci95 - d.mean_diff_vs_tva], fmt="none", ecolor="#444444", lw=0.8, capsize=0)
ax.axhline(0, color="black", lw=0.9)
ax.set_xticks([6, 12, 18, 24, 36, 48, 60, 72, 96, 120, 144, 168, 192, 216, 240])
ax.set_xlim(0, 244)
ax.set_xlabel("Lead time (hours)")
ax.set_ylabel("NSE difference, GNN minus TVA")
ax.set_title("Difference at every 6-hour lead (mean over gauges, 90% range)")
for h in (18, 42, 66):
    v = float(d[d.lead_h == h].mean_diff_vs_tva.iloc[0])
    ax.annotate(f"{h} h", (h, v - 0.012), ha="center", va="top", fontsize=8.5, color=C["TVA"])
from matplotlib.patches import Patch  # noqa: E402

ax.legend([Patch(color=C["GNN"]), Patch(color=C["TVA"]), Patch(color="#BBBBBB")], ["GNN clearly better", "TVA clearly better", "no clear difference"],
          loc="upper left", ncol=3)
save(fig, "f1b_diff_every_lead")

# ---- g1: gauge x lead heat map ------------------------------------------------------------------------------------------------------------------
gl = pd.read_csv(RES / "r15_gauge_by_lead.csv").sort_values("area_km2")
cols = [c for c in gl.columns if c.endswith("h")]
M = gl[cols].to_numpy()
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("tg", [C["TVA"], "#9FB3CC", "#F4F4F4", "#E9A3A3", C["GNN"]])
fig, ax = plt.subplots(figsize=(12.8, 5.6))
im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=-0.3, vmax=0.3, interpolation="nearest")
ax.set_xticks([cols.index(f"{h}h") for h in (6, 24, 48, 72, 96, 120, 168, 240)])
ax.set_xticklabels([6, 24, 48, 72, 96, 120, 168, 240])
ax.set_yticks(range(len(gl)))
ax.set_yticklabels([f"{s}  ({a:,.0f} km²)" for s, a in zip(gl.station, gl.area_km2)], fontsize=7.5)
ax.set_xlabel("Lead time (hours)")
ax.grid(False)
ax.set_title("Gauge by gauge and hour by hour (gauges sorted by drainage area, smallest at top)")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("NSE difference, GNN minus TVA\n(red: GNN better, blue: TVA better)")
save(fig, "g1_gauge_by_lead")

# ---- f2: maps at single leads ---------------------------------------------------------------------------------------------------------------------
import geopandas as gpd  # noqa: E402
from common import INPUTS  # noqa: E402

st = pd.read_csv(RES / "r4_per_gauge.csv")[["station", "lat", "lon"]].merge(gl, on="station")
outline = gpd.read_file(INPUTS["huc2"]).to_crs("EPSG:4326")
states = gpd.read_file(INPUTS["states"]).to_crs("EPSG:4326")
x0, y0, x1, y1 = outline.total_bounds
fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.2), gridspec_kw=dict(wspace=0.04, hspace=0.18))
norm = matplotlib.colors.TwoSlopeNorm(vcenter=0, vmin=-0.3, vmax=0.3)
for ax, h in zip(axes.ravel(), (6, 24, 72, 120)):
    states.boundary.plot(ax=ax, color="#C8C8C8", lw=0.5)
    outline.boundary.plot(ax=ax, color="#555555", lw=1.0)
    dd = st[f"{h}h"]
    sc = ax.scatter(st.lon, st.lat, c=dd.clip(-0.3, 0.3), cmap=cmap, norm=norm, s=46, edgecolor="black", linewidth=0.5, zorder=3)
    ax.set_xlim(x0 - 0.2, x1 + 0.2)
    ax.set_ylim(y0 - 0.2, y1 + 0.2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#999999")
    ax.set_title(f"{h} h: GNN better at {(dd > 0).sum()} of {dd.notna().sum()} gauges", fontsize=11)
cb = fig.colorbar(sc, ax=axes, orientation="horizontal", fraction=0.04, pad=0.04, aspect=45)
cb.set_label("NSE difference, GNN minus TVA (red: GNN better, blue: TVA better)")
save(fig, "f2_gauge_map")

# ---- g0: study area: the gauges on the elevation map (as the paper's basin-attribute figure) -----------------------------------------------------
import shapely  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

attrs = pd.read_csv(REPO / "figures/section3/basin_attributes.csv").set_index("comid")
catch = gpd.read_parquet(INPUTS["catchments"]).to_crs("EPSG:5070")
geoms = []
for g in catch.geometry:
    parts = [Polygon(p.exterior) for p in getattr(g, "geoms", [g])]
    geoms.append(shapely.union_all(parts) if len(parts) > 1 else parts[0])
catch = gpd.GeoDataFrame(catch[["comid"]], geometry=gpd.GeoSeries(geoms, index=catch.index).simplify(120, preserve_topology=True), crs="EPSG:5070").join(attrs, on="comid")
lines = gpd.read_file(INPUTS["flowlines"], columns=["COMID"])
lines = lines[lines.COMID.isin(attrs.index)].set_index("COMID").to_crs("EPSG:5070").join(attrs[["area_km2"]])
out5070, st5070 = outline.to_crs("EPSG:5070"), states.to_crs("EPSG:5070")
pts = gpd.GeoSeries(gpd.points_from_xy(st.lon, st.lat), crs="EPSG:4326").to_crs("EPSG:5070")
EB = [0, 200, 300, 450, 650, 900, 1200, 1500, 1800]
EC = ["#1E6B3A", "#5FA044", "#B4D36B", "#F4E36E", "#F3B13E", "#E4702B", "#B5301F", "#7A1F1A"]
fig, ax = plt.subplots(figsize=(12.8, 5.3))
catch.plot(ax=ax, column="elev_m", cmap=ListedColormap(EC), norm=BoundaryNorm(EB, len(EC)), lw=0, rasterized=True)
st5070.boundary.plot(ax=ax, color="#8C8C8C", lw=0.5)
lines[lines.area_km2 >= 5000].plot(ax=ax, color="#1F6FD1", lw=0.9)
out5070.boundary.plot(ax=ax, color="#14213D", lw=1.2)
ax.scatter(pts.x, pts.y, s=60, color="white", edgecolor="black", linewidth=1.0, zorder=5, label=f"{n} TVA headwater gauges used")
bx0, by0, bx1, by1 = out5070.total_bounds
ax.set_xlim(bx0 - 2e4, bx1 + 2e4)
ax.set_ylim(by0 - 2e4, by1 + 2e4)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(True)
    s.set_color("#999999")
ax.plot([], [], color="#1F6FD1", lw=1.2, label="Rivers draining 5,000 km² or more")
ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#999999")
cax = ax.inset_axes([0.03, 0.91, 0.3, 0.035])
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=BoundaryNorm(EB, len(EC)), cmap=ListedColormap(EC)), cax=cax, orientation="horizontal", ticks=[0, 300, 650, 1200, 1800])
cb.ax.tick_params(labelsize=7.5)
cb.set_label("Mean catchment elevation (m)", fontsize=8.5)
save(fig, "g0_study_area")

# ---- f3: rain on heavy days, and wet / dry at every lead -------------------------------------------------------------------------------------------
r9 = pd.read_csv(RES / "r9_rain_forecast_quality.csv")
r13 = pd.read_csv(RES / "r13_wet_dry_by_lead.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5), gridspec_kw=dict(wspace=0.28, width_ratios=[1, 1.45]))
ax = axes[0]
for src, col in (("TVA forecast rain", C["TVA"]), ("GEFS rain", C["GNN"])):
    d = r9[(r9.source == src) & (r9.day <= 5)]
    ax.plot(d.day, d.heavy_ratio * 100, "o-", color=col, lw=2.2, label=f"{src} (used by {'TVA' if 'TVA' in src else 'our GNN'})")
ax.set_xticks(range(1, 6))
ax.set_xlabel("Forecast day")
ax.set_ylabel("% of observed rain forecast\non heavy-rain days (≥ 25 mm/day)")
ax.set_ylim(0, 100)
ax.set_title("Rain forecasts on heavy-rain days")
ax.legend(loc="lower left", fontsize=9.5)
ax = axes[1]
for wx, col, lab in (("wet", C["TVA"], "Wet: 25 mm or more in the next 3 days"), ("dry", C["GNN"], "Dry: less than 5 mm in the next 3 days")):
    d = r13[(r13.weather == wx) & (r13.lead_h <= 120)]
    ax.plot(d.lead_h, (1 - d.median_mse_ratio) * 100, "o-", ms=3, color=col, lw=2.0, label=lab)
ax.axhline(0, color="black", lw=0.9)
ax.set_xticks([6, 12, 18, 24, 36, 48, 72, 96, 120])
ax.set_xlabel("Lead time (hours)")
ax.set_ylabel("Error reduction, GNN vs TVA (%)\n(positive: GNN smaller error)")
ax.set_title("Wet versus dry weather, every 6-hour lead")
ax.legend(loc="upper right", fontsize=9.5)
save(fig, "f3_weather")

# ---- f5: season at every lead ----------------------------------------------------------------------------------------------------------------------
r14 = pd.read_csv(RES / "r14_season_by_lead.csv")
fig, ax = plt.subplots(figsize=(12.8, 4.3))
for s_, col, lab in (("cool", C["TVA"], "Cool season (Nov–Apr)"), ("warm", "#D4A017", "Warm season (May–Oct)")):
    d = r14[r14.season == s_]
    ax.fill_between(d.lead_h, d.ci5, d.ci95, color=col, alpha=0.15, lw=0)
    ax.plot(d.lead_h, d.mean_diff, "o-", ms=3, color=col, lw=2.0, label=lab)
ax.axhline(0, color="black", lw=0.9)
ax.set_xticks([6, 12, 18, 24, 36, 48, 72, 96, 120, 168, 240])
ax.set_xlim(0, 244)
ax.set_xlabel("Lead time (hours)")
ax.set_ylabel("NSE difference, GNN minus TVA")
ax.set_title("By season (mean over gauges, 90% range)")
ax.legend(loc="upper left")
save(fig, "f5_season")

# ---- g4: KGE parts by lead ----------------------------------------------------------------------------------------------------------------------
r16 = pd.read_csv(RES / "r16_kge_parts_by_lead.csv")
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), gridspec_kw=dict(wspace=0.28))
for ax, k, lab, ref in ((axes[0], "r", "Correlation", 1), (axes[1], "alpha", "Variability ratio (forecast / observed)", 1), (axes[2], "beta", "Volume ratio (forecast / observed)", 1)):
    for m in ("NWM", "LSTM", "TVA", "GNN"):
        d = r16[(r16.model == m) & (r16.lead_h <= 120)]
        ax.plot(d.lead_h, d[k], LS[m], color=C[m], lw=2.4 if m in ("TVA", "GNN") else 1.4, label=LAB[m])
    ax.axhline(ref, color="black", lw=0.8)
    ax.set_xticks([6, 24, 48, 72, 96, 120])
    ax.set_xlabel("Lead time (hours)")
    ax.set_title(lab, fontsize=10.5)
axes[0].legend(loc="lower left", fontsize=9)
save(fig, "g4_kge_parts")

# ---- f6: rain tests with zoom ----------------------------------------------------------------------------------------------------------------------
r11 = pd.read_csv(RES / "r11_extra_runs.csv")
b = r11[r11.series == "GNN_tvagefs"]
ser = [("TVA forecast", b.lead_h.to_numpy(), b.median_nse_TVA.to_numpy(), C["TVA"], "-", 2.6),
       ("Our GNN (GEFS rain)", b.lead_h.to_numpy(), b.median_nse_GNN.to_numpy(), C["GNN"], "-", 2.6),
       ("Our GNN, TVA's rain to day 3 then GEFS", b.lead_h.to_numpy(), b.median_nse_GNN_tvagefs.to_numpy(), C["TVARAIN"], "-", 2.2)]
o = r11[r11.series == "GNN_obsrain"]
ser.append(("Our GNN with observed rain (ceiling)", o.lead_h.to_numpy(), o.median_nse_GNN_obsrain.to_numpy(), C["GNN"], ":", 2.0))
save(full_and_zoom(ser, "Our model with TVA's rain forecast", ylim=(-0.2, 1.0), zlim=(0.3, 1.0)), "f6_rain_experiments")

# ---- p1: measured levers ----------------------------------------------------------------------------------------------------------------------
lv = pd.read_csv(RES / "r17_levers.csv").pivot(index="lever", columns="window", values="median_nse")
order = [("TVA", C["TVA"], "TVA forecast (reference)"), ("GNN (now, GEFS rain)", C["GNN"], "Our GNN now"),
         ("GNN + TVA rain days 1-3", C["TVARAIN"], "+ TVA's rain, days 1–3 (measured)"),
         ("Blend of GNN and TVA (2023-2025)", C["Blend"], "Blend with TVA (measured, 2023–25)"),
         ("GNN + observed rain (ceiling)", "#D9A0A0", "+ perfect rain (ceiling, not reachable)")]
wins = ["day 1", "days 2-3", "days 4-5", "days 6-10"]
fig, ax = plt.subplots(figsize=(12.8, 4.6))
x = np.arange(len(wins))
wdt = 0.16
for k, (key, col, lab) in enumerate(order):
    v = lv.loc[key, wins].to_numpy()
    ax.bar(x + (k - 2) * wdt, v, width=wdt * 0.95, color=col, label=lab)
    for xx, vv in zip(x + (k - 2) * wdt, v):
        ax.text(xx, vv + 0.01, f"{vv:.2f}", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels(["Day 1 (6–24 h)", "Days 2–3 (30–72 h)", "Days 4–5 (78–120 h)", "Days 6–10 (126–240 h)"])
ax.set_ylabel("Median NSE")
ax.set_ylim(0, 0.95)
ax.set_title("Measured effect of each improvement on forecast skill")
ax.legend(loc="upper right", ncol=2, fontsize=9.5)
save(fig, "p1_levers")

# ---- p2: plans as an objective table -------------------------------------------------------------------------------------------------------------
r3 = pd.read_csv(RES / "r3_summary_by_window.csv").set_index("window")
r6 = pd.read_csv(RES / "r6_threshold_skill.csv")
r5 = pd.read_csv(RES / "r5_flow_classes.csv")
csi = lambda tag, m, h: float(r6[(r6.threshold == tag) & (r6.lead_h == h)][f"csi_{m}"].iloc[0])  # noqa: E731
alpha = lambda m, h: float(r16[(r16.model == m) & (r16.lead_h == h)].alpha.iloc[0])  # noqa: E731
fb = r5[(r5.flow_class == "flood (> 99th)") & (r5.window == "day 1")].iloc[0]
plans = [
    ("1  Rain, days 1–3", "TVA's rain as input;\nretrain on its archive",
     f"Days 2–3 NSE: GNN {f2(r3.loc['days 2-3'].nse_GNN)}, TVA {f2(r3.loc['days 2-3'].nse_TVA)};\nwith TVA rain {f2(lv.loc['GNN + TVA rain days 1-3', 'days 2-3'])}",
     "Days 2–3 NSE above TVA,\n90% range above zero", "partly met"),
    ("2  Floods", "Flood-weighted training,\npeak correction,\n31 GEFS members",
     f"Flood CSI, 24 h: GNN {f2(csi('99th', 'GNN', 24))}, TVA {f2(csi('99th', 'TVA', 24))}\nvariability, 24 h: {f2(alpha('GNN', 24))} vs {f2(alpha('TVA', 24))}\nflood volume, day 1: {100 * fb.rel_bias_GNN:.0f}%".replace("-", "−"),
     "Flood CSI ≥ TVA at 24–72 h;\nvolume bias within ±15%", "open"),
    ("3  Blend with TVA", "One weight per lead,\nupdated each season",
     f"Days 2–3 NSE (2023–25): blend {f2(lv.loc['Blend of GNN and TVA (2023-2025)', 'days 2-3'])},\nTVA {f2(lv.loc['TVA (2023-2025)', 'days 2-3'])}, GNN {f2(lv.loc['GNN (2023-2025)', 'days 2-3'])}",
     "Blend ≥ both on a season\nnot used for fitting", "met"),
    ("4  Below dams", "Add observed and planned\nreservoir releases",
     "Not measured: no TVA forecasts\nbelow dams in our data", "Beat TVA at main-stem\npoints at 24–72 h", "needs data"),
    ("5  Robustness", "Five model copies;\nTVA's 12 UTC issues too",
     "One model copy, 00 UTC issues", "Spread across copies\nsmaller than gap to TVA", "planned"),
]
STATUS = {"met": C["Blend"], "partly met": "#D4A017", "open": "#C62828", "needs data": "#7A7A7A", "planned": "#7A7A7A"}
fig, ax = plt.subplots(figsize=(13.0, 6.2))
ax.axis("off")
heads = ["Plan", "What we will do", "Where we are now (measured)", "Pass test", "Status"]
xs = [0.0, 0.165, 0.375, 0.66, 0.885]
for xh, h in zip(xs, heads):
    ax.text(xh, 0.97, h, fontsize=11, fontweight="bold", color="#333333", va="top", transform=ax.transAxes)
ax.plot([0, 1], [0.915, 0.915], color="#999999", lw=1, transform=ax.transAxes)
for i, (p, do, now, test, status) in enumerate(plans):
    y = 0.865 - i * 0.178
    for xx, t in zip(xs[:4], (p, do, now, test)):
        ax.text(xx, y, t, fontsize=10 if xx else 11, fontweight="bold" if xx == 0 else "normal", va="top", transform=ax.transAxes, linespacing=1.35)
    col = STATUS[status]
    ax.add_patch(plt.Rectangle((xs[4], y - 0.075), 0.11, 0.07, color=col, alpha=0.18, transform=ax.transAxes, lw=0))
    ax.text(xs[4] + 0.008, y - 0.04, status, fontsize=9.5, va="center", transform=ax.transAxes, color="#222222")
    ax.plot([0, 1], [y - 0.15, y - 0.15], color="#E2E2E2", lw=0.8, transform=ax.transAxes)
save(fig, "p2_plans")

# ---- p3: what TVA could provide, and which gap each item addresses ------------------------------------------------------------------------------
items = ["Archive of TVA rain forecasts (2000 on)", "Observed basin rain and data arrival times", "Observed and planned reservoir releases",
         "TVA forecasts at regulated / main-stem points", "Action and flood stages per gauge", "How the forecast is made (model, adjustments)",
         "Priority locations and lead times"]
gaps = ["Rain,\ndays 1–3", "Floods", "Below\ndams", "Real-time\nuse", "Scoring what\nTVA acts on"]
fill = np.array([[2, 1, 0, 0, 0], [1, 1, 0, 2, 0], [0, 1, 2, 1, 0], [0, 0, 2, 0, 1], [0, 2, 0, 0, 2], [1, 0, 0, 2, 1], [0, 0, 0, 1, 2]])
gap_now = [f"now: days 2–3 NSE {f2(r3.loc['days 2-3'].GNN_minus_TVA)}".replace("-", "−"), f"now: flood CSI 24 h {f2(csi('99th', 'GNN', 24) - csi('99th', 'TVA', 24))}".replace("-", "−"), "not yet measured", "not yet measured", "not yet measured"]
fig, ax = plt.subplots(figsize=(13.0, 5.4))
ax.set_xlim(-0.5, len(gaps) - 0.5)
ax.set_ylim(len(items) - 0.5, -1.6)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks([])
ax.set_yticks(range(len(items)))
ax.set_yticklabels(items, fontsize=11)
ax.tick_params(length=0)
for j, g in enumerate(gaps):
    ax.text(j, -1.05, g, ha="center", va="center", fontsize=10.5, fontweight="bold")
    ax.text(j, -0.55, gap_now[j], ha="center", va="center", fontsize=8.5, color="#666666")
for i in range(len(items)):
    ax.axhline(i, color="#EEEEEE", lw=0.8, zorder=0)
    for j in range(len(gaps)):
        if fill[i, j] == 2:
            ax.scatter(j, i, s=260, color=C["TVA"], zorder=3)
        elif fill[i, j] == 1:
            ax.scatter(j, i, s=260, facecolor="white", edgecolor=C["TVA"], linewidth=2, zorder=3)
ax.scatter([], [], s=120, color=C["TVA"], label="main use")
ax.scatter([], [], s=120, facecolor="white", edgecolor=C["TVA"], linewidth=2, label="also helps")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=10)
save(fig, "p3_tva_data")
print("figures2 written")

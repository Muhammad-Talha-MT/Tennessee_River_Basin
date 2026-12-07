"""TVA meeting figures, reach level (h0-h6), from meeting_tva/results/q*.csv, the paper's per-reach table (reports/section5/s5_perreach_nse.csv)
and reach_event.npz. Style as figures2.py; maps on the elevation basemap of the paper's basin-attribute figure.
Run: python meeting_tva/scripts/figures3.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from shapely.geometry import Polygon

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "section3"))
from common import INPUTS  # noqa: E402

RES, FIG = REPO / "meeting_tva/results", REPO / "meeting_tva/figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.7,
                     "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 10, "savefig.dpi": 200, "figure.facecolor": "white"})
C = {"TVA": "#1F3A5F", "GNN": "#C62828", "LSTM": "#E08A1E", "NWM": "#7A7A7A", "TRANSFER": "#2E7D32", "RETRO": "#000000"}
CRS = "EPSG:5070"
EB = [0, 200, 300, 450, 650, 900, 1200, 1500, 1800]
EC = ["#1E6B3A", "#5FA044", "#B4D36B", "#F4E36E", "#F3B13E", "#E4702B", "#B5301F", "#7A1F1A"]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def frame(ax, b):
    ax.set_xlim(b[0] - 2e4, b[2] + 2e4)
    ax.set_ylim(b[1] - 2e4, b[3] + 2e4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#999999")


attrs = pd.read_csv(REPO / "figures/section3/basin_attributes.csv").set_index("comid")
outline = gpd.read_file(INPUTS["huc2"]).to_crs(CRS)
states = gpd.read_file(INPUTS["states"]).to_crs(CRS)
B = outline.total_bounds
lines = gpd.read_file(INPUTS["flowlines"], columns=["COMID"])
lines = lines[lines.COMID.isin(attrs.index)].set_index("COMID").to_crs(CRS).join(attrs[["area_km2"]])

# ---- h0: the 128 USGS gauges and 29 TVA stations on the elevation map ------------------------------------------------------------------------------------------
catch = gpd.read_parquet(INPUTS["catchments"]).to_crs(CRS)
geoms = [shapely.union_all([Polygon(p.exterior) for p in getattr(g, "geoms", [g])]) if g.geom_type == "MultiPolygon" else Polygon(g.exterior) for g in catch.geometry]
catch = gpd.GeoDataFrame(catch[["comid"]], geometry=gpd.GeoSeries(geoms, index=catch.index).simplify(120, preserve_topology=True), crs=CRS).join(attrs, on="comid")
loc = pd.read_csv(RES / "q1_gauge_locations.csv", dtype={"id": str})
pts = gpd.GeoSeries(gpd.points_from_xy(loc.lon, loc.lat), crs="EPSG:4326").to_crs(CRS)
loc["x"], loc["y"] = pts.x.to_numpy(), pts.y.to_numpy()
for k in loc.index[loc.lat.isna()]:  # gauges without coordinates in the table: drawn at the downstream end of their river reach
    geom = lines.geometry.loc[int(loc.comid[k])]
    geom = geom.geoms[-1] if geom.geom_type == "MultiLineString" else geom
    loc.loc[k, ["x", "y"]] = geom.coords[-1][:2]
assert loc[["x", "y"]].notna().all().all()
fig, ax = plt.subplots(figsize=(12.8, 5.4))
catch.plot(ax=ax, column="elev_m", cmap=ListedColormap(EC), norm=BoundaryNorm(EB, len(EC)), lw=0, rasterized=True, alpha=0.85)
states.boundary.plot(ax=ax, color="#8C8C8C", lw=0.5)
lines[lines.area_km2 >= 500].plot(ax=ax, color="#1F6FD1", lw=0.5)
lines[lines.area_km2 >= 5000].plot(ax=ax, color="#1F6FD1", lw=1.1)
outline.boundary.plot(ax=ax, color="#14213D", lw=1.2)
u = loc[loc.source == "USGS"]
t = loc[loc.source == "TVA station"]
assert len(u) == 128 and len(t) == 29
ax.scatter(u.x, u.y, s=30, color="white", edgecolor="black", lw=0.8, zorder=5, label=f"USGS gauges ({len(u)})")
ax.scatter(t.x, t.y, s=62, marker="^", color=C["TVA"], edgecolor="white", lw=0.6, zorder=6, label=f"TVA stations used in the comparison ({len(t)})")
ax.plot([], [], color="#1F6FD1", lw=1.0, label="Rivers draining 500 km² or more")
frame(ax, B)
ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#999999", fontsize=9.5)
cax = ax.inset_axes([0.03, 0.91, 0.28, 0.035])
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=BoundaryNorm(EB, len(EC)), cmap=ListedColormap(EC)), cax=cax, orientation="horizontal", ticks=[0, 300, 650, 1200, 1800])
cb.ax.tick_params(labelsize=7.5)
cb.set_label("Mean catchment elevation (m)", fontsize=8.5)
save(fig, "h0_all_gauges")

# ---- h1: where the rivers are vs where the gauges are --------------------------------------------------------------------------------------------
q1 = pd.read_csv(RES / "q1_coverage.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.3), gridspec_kw=dict(wspace=0.3))
x = np.arange(len(q1))
ax = axes[0]
ax.bar(x, q1.share_reaches * 100, color="#1F6FD1", width=0.6)
for xx, v in zip(x, q1.share_reaches * 100):
    ax.text(xx, v + 1, f"{v:.0f}%", ha="center", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(q1.area_class)
ax.set_xlabel("Drainage area (km²)")
ax.set_ylabel("% of the 58,834 river reaches")
ax.set_title("Where the rivers are")
ax = axes[1]
ax.bar(x - 0.18, q1.usgs_gauges, width=0.34, color="white", edgecolor="black", label="USGS gauges (128)")
ax.bar(x + 0.18, q1.tva_stations, width=0.34, color=C["TVA"], label="TVA stations used (29)")
for xx, v in zip(x - 0.18, q1.usgs_gauges):
    ax.text(xx, v + 1, str(v), ha="center", fontsize=9.5)
for xx, v in zip(x + 0.18, q1.tva_stations):
    ax.text(xx, v + 1, str(v), ha="center", fontsize=9.5)
ax.set_xticks(x)
ax.set_xticklabels(q1.area_class)
ax.set_xlabel("Drainage area (km²)")
ax.set_ylabel("Number of stations")
ax.set_title("Where the gauges are")
ax.set_ylim(0, q1.usgs_gauges.max() * 1.18)
ax.legend(loc="upper right")
save(fig, "h1_coverage")

# ---- h2: skill at every reach by drainage area ---------------------------------------------------------------------------------------------------
q2 = pd.read_csv(RES / "q2_reach_skill_by_area.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.3), gridspec_kw=dict(wspace=0.28))
for ax, col, lab in ((axes[0], "median_nse", "Median NSE against the NWM retrospective"), (axes[1], "share_nse_above_0", "% of reaches with NSE above 0")):
    for k, (m, name, off) in enumerate((("M0", "Our GNN", -0.27), ("LSTM", "LSTM", 0), ("NWM", "NWM forecast", 0.27))):
        v = q2[f"{m}_{col}"].to_numpy() * (100 if "share" in col else 1)
        if "median" in col:
            v = np.clip(v, -1, None)
        ax.bar(np.arange(len(q2)) + off, v, width=0.26, color=C["GNN" if m == "M0" else m], label=name)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(np.arange(len(q2)))
    ax.set_xticklabels(q2.area_km2)
    ax.set_xlabel("Drainage area (km²)")
    ax.set_title(lab, fontsize=11)
axes[0].set_ylim(-1.05, 0.5)
axes[0].text(0.98, 0.95, "bars cut at −1", transform=axes[0].transAxes, fontsize=8.5, color="#777777", ha="right")
axes[1].set_ylim(0, 115)
axes[1].legend(loc="upper center", ncol=3)
save(fig, "h2_reach_skill_by_area")

# ---- h3: map of reach skill (GNN and NWM forecast) -----------------------------------------------------------------------------------------------
pr = pd.read_csv(REPO / "reports/section5/s5_perreach_nse.csv").set_index("comid")
L = lines.join(pr[["nse_M0", "nse_NWM"]])
cmap = ListedColormap(["#7A1F1A", "#E4702B", "#F4E36E", "#B4D36B", "#2E8B57", "#1E6B3A"])
norm = BoundaryNorm([-10, -0.5, 0, 0.2, 0.4, 0.6, 1.0], cmap.N)
fig, axes = plt.subplots(1, 2, figsize=(13.0, 3.9), gridspec_kw=dict(wspace=0.03))
for ax, col, title in ((axes[0], "nse_M0", "Our GNN"), (axes[1], "nse_NWM", "NWM forecast")):
    states.boundary.plot(ax=ax, color="#C8C8C8", lw=0.5)
    sub = L[L[col].notna()]
    sub.plot(ax=ax, column=col, cmap=cmap, norm=norm, lw=(0.25 + 1.4 * (np.log10(sub.area_km2.clip(1, 1e5)) / 5)), rasterized=True)
    L[L[col].isna()].plot(ax=ax, color="#E3E3E3", lw=0.2, rasterized=True)
    outline.boundary.plot(ax=ax, color="#444444", lw=0.8)
    frame(ax, B)
    ax.set_title(f"{title}: median NSE {np.nanmedian(L[col]):.2f}, NSE above 0 at {100 * np.mean(L[col].dropna() > 0):.0f}% of reaches", fontsize=10.5)
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, orientation="horizontal", fraction=0.05, pad=0.03, aspect=50,
                  ticks=[-0.5, 0, 0.2, 0.4, 0.6, 1.0])
cb.set_label("NSE against the NWM retrospective, days 1–5 (gray: not scored)")
save(fig, "h3_reach_skill_map")

# ---- h4: gauges a model never saw ------------------------------------------------------------------------------------------------------------------
q3 = pd.read_csv(RES / "q3_unseen_gauges_by_lead.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.3), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, p, title in ((axes[0], "heldout", "Random gauges withheld"), (axes[1], "blocked", "Whole basins withheld")):
    d = q3[q3.protocol == p]
    for m, name in (("NWM", "NWM forecast"), ("LSTM", "LSTM, never saw the gauge"), ("M0", "Our GNN, never saw the gauge")):
        s = d[d.model == m].sort_values("lead_h")
        ax.plot(s.lead_h / 24, s.median_nse, "--" if m == "NWM" else "-", color=C["GNN" if m == "M0" else m], lw=2.4 if m == "M0" else 1.6, label=name)
    ax.set_xlim(0.25, 10)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Lead time (days)")
    ax.set_title(f"{title} (n = {int(d.n.iloc[0])})", fontsize=11)
axes[0].set_ylabel("Median NSE against USGS observations")
axes[0].set_ylim(-0.4, 1.0)
axes[1].legend(loc="upper right")
save(fig, "h4_unseen_gauges")

# ---- h5: forecasting the reach vs copying the nearest gauge ----------------------------------------------------------------------------------------------
q4 = pd.read_csv(RES / "q4_transfer.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.3), gridspec_kw=dict(wspace=0.25, width_ratios=[1.3, 1]))
ax = axes[0]
for col, c, ls, lab in (("NWM forecast", C["NWM"], "--", "NWM forecast"), ("Nearest gauge's forecast, area-scaled", C["TRANSFER"], "-", "Nearest gauge's forecast, scaled by area"),
                        ("GNN at the reach (never saw the gauge)", C["GNN"], "-", "Our GNN at the reach (never saw the gauge)")):
    ax.plot(q4.lead_h, q4[col], ls, color=c, lw=2.4 if "GNN" in col else 1.8, marker="o" if "GNN" in col or "Nearest" in col else None, ms=2.5, label=lab)
ax.set_xlim(0, 120)
ax.set_xticks([6, 24, 48, 72, 96, 120])
ax.set_ylim(-0.2, 1.0)
ax.set_xlabel("Lead time (hours)")
ax.set_ylabel("Median NSE against USGS observations")
ax.set_title(f"At {int(q4.gauges.iloc[0])} gauges withheld from our model", fontsize=11)
ax.legend(loc="upper right", fontsize=9.5)
ax = axes[1]
ax.axhline(0, color="black", lw=0.9)
ax.fill_between(q4.lead_h, q4.ci5, q4.ci95, color=C["GNN"], alpha=0.18, lw=0)
ax.plot(q4.lead_h, q4.gnn_minus_transfer, color=C["GNN"], lw=2.2)
ax.set_xlim(0, 240)
ax.set_xticks([6, 48, 96, 144, 192, 240])
ax.set_xlabel("Lead time (hours)")
ax.set_ylabel("NSE gain over copying the nearest gauge")
ax.set_title("Gain (mean over gauges, 90% range)", fontsize=11)
save(fig, "h5_transfer")

# ---- h6: the March 2021 flood at every reach -------------------------------------------------------------------------------------------------------
z = np.load("/data/tva_data/models/tva_meeting/reach_event.npz", allow_pickle=True)
i = list(z["issue"]).index("2021-03-27 00:00:00")
A = attrs.reindex(z["comid"]).area_km2.to_numpy()
spec = {k: np.nanmax(z[k][i, :12], axis=0) * 21.6 / np.maximum(A, 0.01) for k in ("retro", "gnn", "nwm")}  # peak 6-h flow as runoff depth, mm per 6 h
EV = lines.copy()
for k, v in spec.items():
    EV[k] = pd.Series(v, index=z["comid"]).reindex(EV.index)
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.4), gridspec_kw=dict(wspace=0.03))
lnorm = LogNorm(vmin=0.5, vmax=30)
for ax, k, title in ((axes[0], "retro", "NWM retrospective (reference)"), (axes[1], "gnn", "Our GNN forecast"), (axes[2], "nwm", "NWM forecast")):
    sub = EV[EV[k].notna()]
    sub.plot(ax=ax, column=k, cmap="YlGnBu", norm=lnorm, lw=(0.25 + 1.3 * (np.log10(sub.area_km2.clip(1, 1e5)) / 5)), rasterized=True)
    outline.boundary.plot(ax=ax, color="#444444", lw=0.8)
    frame(ax, B)
    ax.set_title(title, fontsize=10.5)
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=lnorm, cmap="YlGnBu"), ax=axes, orientation="horizontal", fraction=0.06, pad=0.04, aspect=55)
cb.set_label("Peak flow in the first 72 h after the 27 Mar 2021 issue, as runoff depth (mm per 6 h)")
save(fig, "h6_event_reaches")
print("figures3 written")

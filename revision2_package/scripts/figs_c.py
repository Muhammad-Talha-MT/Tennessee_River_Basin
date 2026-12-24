"""Part C figures 1-3 (figures/revision2): fig5_contrasts (main result), fig7_upstream (with the 6-48 h panel), figS7b_percentile_gauges (fixed rule). Saved forecasts only."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "section5"))
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style

REPO = HERE.parents[1]
style.FIG = REPO / "figures/revision2"
R = REPO / "reports/revision2"
PROT = {"gauged": ("o", "#000000", "Gauged"), "heldout": ("s", "#1F78B4", "Random hold-out"), "blocked": ("^", "#C62828", "Blocked basins")}


def c1():
    t = pd.read_csv(R / "b4_signflip.csv")
    rows = [("GNN - LSTM", "Distributed framework\nvs. regional LSTM"), ("GNN - GNN-noMP", "Message passing"), ("GNN-noIns - GNN-Instant", "Routing\n(delay and dispersion)"), ("GNN - GNN-noIns", "Gauge insertion")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), sharey=True)
    fig.subplots_adjust(left=0.205, right=0.985, bottom=0.235, top=0.925, wspace=0.06)
    for ax, met, k in zip(axes, ("nse", "kge"), "ab"):
        if met == "nse":
            ax.axvspan(-0.02, 0.02, color="#E8E8E8", lw=0, zorder=0)
        ax.axvline(0, color="#000000", lw=1.0, zorder=1)
        for i, (c, _) in enumerate(rows):
            have = [p for p in PROT if len(t[(t.p == p) & (t.contrast == c)]) and not (p == "blocked" and c == "GNN - GNN-noIns")]
            for j, p in enumerate(have):
                r = t[(t.p == p) & (t.contrast == c)].iloc[0]
                y = i + (j - (len(have) - 1) / 2) * 0.25
                mk, col, _ = PROT[p]
                ax.plot([r[f"h5_{met}"], r[f"h95_{met}"]], [y, y], color=col, lw=1.0, solid_capstyle="butt", zorder=2)
                ax.plot([r[f"g5_{met}"], r[f"g95_{met}"]], [y, y], color=col, lw=3.6, alpha=0.55, solid_capstyle="butt", zorder=3)
                ax.plot(r[f"mean_{met}"], y, mk, color=col, ms=5.2, mec="white", mew=0.5, zorder=4)
            if i:
                ax.axhline(i - 0.5, color="#BBBBBB", lw=0.6)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"({k})", loc="left")
        ax.set_xlabel(f"Difference in {met.upper()}, days 1-5")
        lo = min(t.loc[t.contrast.isin([c for c, _ in rows]), [f"h5_{met}", f"g5_{met}"]].min())
        hi = max(t.loc[t.contrast.isin([c for c, _ in rows]), [f"h95_{met}", f"g95_{met}"]].max())
        ax.set_xlim(lo - 0.012, hi + 0.012)
        ax.set_xticks([v for v in (-0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2) if lo - 0.012 <= v <= hi + 0.012])
    axes[0].set_yticks(range(len(rows)), [l for _, l in rows])
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    h = [Line2D([], [], marker=m, color=c, ls="", ms=5.2, label=l) for m, c, l in PROT.values()]
    h += [Line2D([], [], color="#777777", lw=3.6, label="90%, gauges"), Line2D([], [], color="#777777", lw=1.0, label="90%, HUC-8 subbasins")]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.53, 0.005), columnspacing=1.2, handletextpad=0.4, fontsize=7.5)
    style.save(fig, "fig5_contrasts", list(axes))


def c2():
    pl = style.read("s5_5a_position_by_lead.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.165, top=0.905, wspace=0.12)
    pos = axes[2].get_position()
    axes[2].set_position([pos.x0 + 0.045, pos.y0, pos.width - 0.045, pos.height])
    names = {"nested": "Visible gauge upstream", "headwater": "None upstream"}
    for k, (ax, p) in enumerate(zip(axes, ("gauged", "heldout", "heldout"))):
        ax.axhline(0, color="#000000", lw=0.8)
        for grp, col in (("nested", style.NESTED), ("headwater", style.HEADWATER)):
            if k == 2 and grp == "headwater":
                continue
            d = pl[(pl.protocol == p) & (pl.group == grp)].sort_values("lead_h")
            if k == 2:
                d = d[d.lead_h <= 48]
            ax.fill_between(d.lead_h, d.ci5, d.ci95, color=col, alpha=0.15, lw=0)
            ax.plot(d.lead_h, d.mean_diff, color=col, lw=1.5, marker="o" if k == 2 else None, ms=3.5, label=f"{names[grp]} (n = {int(d.n.max())})")
        ax.set_title(f"({'abc'[k]}) {['Gauged', 'Random hold-out', 'Random, 6-48 h'][k]}")
        ax.set_xlabel("Lead time (h)")
        ax.set_ylim(-0.065, 0.08)
        ax.set_yticks([-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08])
        if k < 2:
            ax.set_xlim(6, 240)
            ax.set_xticks([6, 48, 96, 144, 192, 240])
            ax.legend(loc="upper right", fontsize=7)
    axes[1].tick_params(labelleft=False)
    axes[2].set_xlim(4, 50)
    axes[2].set_xticks([6, 12, 18, 24, 36, 48])
    axes[0].set_ylabel("Difference in NSE, GNN - GNN-noIns")
    style.save(fig, "fig7_upstream", list(axes))


def c3_data():
    sys.path.insert(0, str(HERE))
    import r2
    data, sc, base = r2.load("heldout")
    d15 = {m: r2.V.days15(sc[m]["nse"]) for m in ("M0", "LSTM", "NWM")}
    i = np.flatnonzero(base)
    x = d15["M0"][i]
    step = np.load(r2.V.A / "eval_M0_s1/forecasts_ungauged.npz")["step"].astype(int)
    G, times = r2.G, r2.times
    test = np.flatnonzero((times >= pd.Timestamp("2020-09-23")) & (times < pd.Timestamp("2026-01-01")))
    top, ser = [], []
    for k, q in enumerate((10, 50, 90), 1):
        g = i[np.argmin(np.abs(x - np.percentile(x, q)))]
        peak = int(test[np.nanargmax(G.observed[test, g])])
        lo, hi = times[peak] - pd.Timedelta(days=30), times[peak] + pd.Timedelta(days=30)
        top.append(dict(rank=k, percentile=q, usgs_id=r2.USGS[g], area_km2=r2.AREA[g], percentile_value=np.percentile(x, q), **{f"nse_{m}_days1_5": d15[m][g] for m in d15},
                        **{f"nse_{m}_{h}h": sc[m]["nse"][h // 6 - 1][g] for m in d15 for h in (24, 72)}, peak_time=str(times[peak])))
        for h in (24, 72):
            li = h // 6 - 1
            for n, s in enumerate(step):
                if lo <= times[s + li] <= hi:
                    ser.append(dict(rank=k, lead_h=h, valid_time=times[s + li], observed=G.observed[s + li, g], **{m: data[m][1][n, li, g] for m in d15}))
    top, ser = pd.DataFrame(top), pd.DataFrame(ser)
    top.to_csv(R / "c3_percentile_gauges.csv", index=False)
    ser.to_csv(R / "c3_series.csv", index=False)
    print(top.round(3).T.to_string())


def c3():
    c3_data()
    top = pd.read_csv(R / "c3_percentile_gauges.csv", dtype={"usgs_id": str})
    ser = pd.read_csv(R / "c3_series.csv", parse_dates=["valid_time"])
    n = len(top)
    fig, axes = plt.subplots(n, 2, figsize=(7.2, 1.75 * n + 0.6), sharey="row")
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.135, top=0.925, wspace=0.08, hspace=0.95)
    for r, row in top.iterrows():
        for c, h in enumerate((24, 72)):
            ax = axes[r, c]
            d = ser[(ser["rank"] == row["rank"]) & (ser.lead_h == h)].sort_values("valid_time")
            for m in ("NWM", "LSTM", "M0"):
                ax.plot(d.valid_time, d[m], ls=style.STYLE[m], color=style.COLOR[m], lw=style.WIDTH[m], label=style.DISPLAY[m])
            ax.plot(d.valid_time, d.observed, "o", color="#000000", ms=2.4, label="Observed", zorder=5)
            ax.set_xlim(d.valid_time.min() - pd.Timedelta(hours=12), d.valid_time.max() + pd.Timedelta(hours=12))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=15))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            ax.tick_params(labelsize=7)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("–".join(str(y) for y in sorted({d.valid_time.min().year, d.valid_time.max().year})), fontsize=7, labelpad=1)
            nse = "   ".join(f"{style.DISPLAY[m]} {row[f'nse_{m}_{h}h']:.2f}" for m in ("M0", "LSTM", "NWM"))
            letter = "abcdef"[2 * r + c]
            head = f"({letter}) {int(row.percentile)}th percentile: USGS {row.usgs_id}, {row.area_km2:,.0f} km², {h} h" if c == 0 else f"({letter}) {h} h"
            ax.set_title(f"{head}\nNSE: {nse}", fontsize=7.2, loc="left", pad=3)
            if c == 0:
                ax.set_ylabel("Discharge (m³ s⁻¹)", fontsize=7.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, bbox_to_anchor=(0.54, 0.0), columnspacing=1.5)
    style.save(fig, "figS7b_percentile_gauges", list(axes.ravel()), lines=False)


for name in sys.argv[1:] or ("c1", "c2", "c3"):
    globals()[name]()

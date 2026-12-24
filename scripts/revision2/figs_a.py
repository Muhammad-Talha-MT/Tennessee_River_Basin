"""Figures of Part A: figA2_routing_travel_time, figA3_insertion_travel_time (figures/revision2). Style of scripts/section5/style.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/section5"))
import style

style.FIG = REPO / "figures/revision2"
R = REPO / "reports/revision2"
RAMP = ["#9EC9EE", "#4A90D0", "#1F5C9E", "#0B2545"]  # ordered classes: one hue, light to dark
MARK = ["o", "s", "^", "D"]


def a2():
    t = pd.read_csv(R / "a2_gauges.csv")
    c = pd.read_csv(R / "a2_classes.csv")
    c = c[(c.metric == "nse") & (c.lead == "days 1-5") & (c.R == "learned")]
    lab = ["< 200 km²", "200-600 km²", "600-2,000 km²", "> 2,000 km²"]
    edges = [0, 0.5, 1, 2, 4, np.inf]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.255, top=0.92, wspace=0.05)
    xlo, xhi = t.R_learned.min() / 1.25, t.R_learned.max() * 1.25
    for ax, p, k, name in zip(axes, ("heldout", "blocked"), "ab", ("Random hold-out", "Blocked basins")):
        d = t[t.protocol == p]
        ax.axhline(0, color="#000000", lw=0.8, zorder=2)
        ax.axvline(1, color="#555555", lw=1.0, ls="--", zorder=2)
        ax.set_ylim(-0.36, 0.30)
        ax.set_yticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2])
        for _, q in d[d["gain_nse_days 1-5"] > 0.30].iterrows():  # beyond the axis: arrow at the edge with the value
            ax.annotate("", (q.R_learned, 0.297), (q.R_learned, 0.245), arrowprops=dict(arrowstyle="-|>", color="#000000", lw=0.9))
            left = q.R_learned < 5
            ax.text(q.R_learned * (1 / 1.06 if left else 1.06), 0.262, f"+{q['gain_nse_days 1-5']:.2f}", ha="right" if left else "left", va="center", fontsize=7.2)
        g = np.digitize(d.area_km2, [200, 600, 2000])
        for j in range(4):
            q = d[g == j]
            ax.scatter(q.R_learned, q["gain_nse_days 1-5"], s=20, marker=MARK[j], c=RAMP[j], edgecolors="white", linewidths=0.4, zorder=3, label=lab[j])
        for j, (_, r) in enumerate(c[c.protocol == p].iterrows()):
            if r.n < 3:
                continue
            x = np.exp(np.log(d.R_learned[(d.R_learned >= edges[j]) & (d.R_learned < edges[j + 1])]).mean())
            ax.errorbar(x, r["mean"], yerr=[[r["mean"] - r.g5], [r.g95 - r["mean"]]], fmt="_", color="#C62828", ms=11, mew=2, elinewidth=1.4, capsize=2.5, zorder=5,
                        label="Class mean, 90% interval" if j == int(c[c.protocol == p].reset_index().query("n >= 3").index[0]) else None)
        ax.set_xscale("log")
        ax.set_xlim(xlo, xhi)
        ticks = [v for v in (0.1, 0.25, 0.5, 1, 2, 4, 8, 16) if xlo <= v <= xhi]
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Upstream travel time / 6 h step")
        ax.set_title(f"({k}) {name}", loc="left")
    axes[0].set_ylabel("Routing gain in NSE, days 1-5")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7.2, handletextpad=0.3, columnspacing=1.2, bbox_to_anchor=(0.53, 0.005))
    style.save(fig, "figA2_routing_travel_time", list(axes))


def a3():
    g = pd.read_csv(R / "a3_gain_by_travel_time.csv")
    g = g[(g.operator == "current") & (g.lead_h != "days 1-5")].assign(lead_h=lambda x: x.lead_h.astype(int))
    g = g[g.lead_h <= 72]
    t = pd.read_csv(R / "a1_a3_gauges.csv")
    t = t[t.travel_time_h.notna()]
    labels = list(dict.fromkeys(g.group))
    col = dict(zip(labels, ["#D99A00", "#1B9E77", "#3B6FB6", "#3B1F5B"]))  # distinct hues, light to dark: four overlapping bands
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.255, top=0.93, wspace=0.24)
    a.axhline(0, color="#000000", lw=0.8)
    for j, c in enumerate(labels):
        d = g[g.group == c].sort_values("lead_h")
        a.fill_between(d.lead_h, d.g5, d.g95, color=col[c], alpha=0.13, lw=0)
        for e in ("g5", "g95"):
            a.plot(d.lead_h, d[e], color=col[c], lw=0.6, alpha=0.7)
        a.plot(d.lead_h, d["mean"], color=col[c], lw=1.6, marker=MARK[j], ms=3.8, label=f"{c} (n = {int(d.n.max())})")
        q = t[t["class"] == c]
        b.scatter(q.travel_time_h, q.duration_h_current, s=24, marker=MARK[j], color=col[c], edgecolors="white", linewidths=0.5, zorder=3, label=c)
    a.set_xlim(4, 74)
    a.set_xticks([6, 12, 24, 36, 48, 60, 72])
    a.set_xlabel("Lead time (h)")
    a.set_ylabel("Insertion gain in NSE")
    a.set_title("(a)", loc="left")
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, title="Travel time from nearest visible upstream gauge", title_fontsize=7.5, fontsize=7.5, loc="lower center", ncol=4, bbox_to_anchor=(0.54, 0.005))
    b.set_xscale("log")
    lo, hi = t.travel_time_h.min() / 1.3, t.travel_time_h.max() * 1.3
    b.set_xlim(lo, hi)
    ticks = [v for v in (0.5, 1, 3, 6, 12, 24, 48, 96, 192) if lo <= v <= hi]
    b.set_xticks(ticks, [f"{v:g}" for v in ticks])
    b.minorticks_off()
    b.set_ylim(-8, 250)
    b.set_yticks([0, 48, 96, 144, 192, 240])
    b.set_xlabel("Travel time from nearest visible upstream gauge (h)")
    b.set_ylabel("Duration of the benefit (h)")
    b.set_title("(b)", loc="left")
    style.save(fig, "figA3_insertion_travel_time", [a, b])


for name in sys.argv[1:] or ("a2", "a3"):
    globals()[name]()

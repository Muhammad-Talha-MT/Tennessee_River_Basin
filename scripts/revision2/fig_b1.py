"""figB1_gain_summary: mean paired NSE difference over days 1-5 with 90% intervals, one panel per protocol; network mechanisms under forecast and observed rain, and the
gain from observed rain. Reads reports/revision2/b1_contrasts.csv and b1_gains.csv (scripts/revision2/b1.py)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "section5"))
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import style

style.FIG = HERE.parents[1] / "figures/revision2"
R = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "reports/revision2"
c, g = (pd.read_csv(R / f"b1_{k}.csv").query("metric == 'nse' and lead == 'days 1-5'") for k in ("contrasts", "gains"))
c = c[c.gauges == "all"]
ROWS = [("message passing", "Message passing"), ("routing", "Routing\n(delay and dispersion)"), ("insertion", "Gauge insertion"), ("GNN", "Observed rain, GNN"), ("LSTM", "Observed rain, LSTM")]
PROT = {"gauged": ("#000000", "(a) Gauged"), "heldout": ("#1F78B4", "(b) Random hold-out"), "blocked": ("#C62828", "(c) Blocked basins")}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True, sharex=True)
fig.subplots_adjust(left=0.185, right=0.985, bottom=0.265, top=0.915, wspace=0.07)
for ax, (p, (col, title)) in zip(axes, PROT.items()):
    ax.axvline(0, color="#000000", lw=1.0, zorder=1)
    ax.axhline(2.5, color="#BBBBBB", lw=0.8)

    def draw(r, y, fill):
        ax.plot([r.h5, r.h95], [y, y], color=col, lw=0.9, zorder=2)
        ax.plot([r.g5, r.g95], [y, y], color=col, lw=3.2, alpha=0.5, solid_capstyle="butt", zorder=3)
        ax.plot(r["mean"], y, "o", color=col, mfc=col if fill else "white", mec=col, mew=1.1, ms=4.8, zorder=4)
    for i, (k, _) in enumerate(ROWS):
        if i < 3:
            q = c[(c.protocol == p) & (c.contrast == k)]
            if len(q) and not (p == "blocked" and k == "insertion"):
                draw(q[q.rain == "gefs"].iloc[0], i - 0.17, True)
                draw(q[q.rain == "native"].iloc[0], i + 0.17, False)
            else:
                ax.text(0.02, i, "not tested", va="center", fontsize=7, color="#555555")
        else:
            draw(g[(g.protocol == p) & (g.model == k) & (g.gain == "iii - i")].iloc[0], i, True)
    ax.set_title(title, loc="left")
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(range(len(ROWS)), [l for _, l in ROWS])
axes[1].set_xlabel("Difference in NSE, days 1-5")
h = [Line2D([], [], marker="o", color="#555555", mfc=f, ls="", ms=4.8, label=l) for f, l in (("#555555", "Forecast rain / rain gain"), ("white", "Mechanism under observed rain"))]
h += [Line2D([], [], color="#999999", lw=3.2, label="90%, gauges"), Line2D([], [], color="#555555", lw=0.9, label="90%, HUC-8")]
fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.55, 0.0), columnspacing=1.2, handletextpad=0.4, fontsize=7.2)
style.save(fig, "figB1_gain_summary", list(axes))

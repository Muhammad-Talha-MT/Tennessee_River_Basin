"""TVA meeting: flood peak size and peak timing (TVA asked for both). Reads aligned.npz and results/stations.csv; writes results/s1_peak_events.csv,
s2_peak_summary.csv and figures/p0_peaks.png.

Events: at each of the 29 gauges, observed six-hour mean flow above the gauge's training-period 99th percentile, test period; peaks at least 5 days apart.
Forecasts: the daily 00 UTC issue d = 0, 1, 2, 3 days before the peak's day (so the peak is 0-18, 24-42, 48-66, 72-90 h ahead). The forecast peak is the
largest forecast value within +/- 48 h of the observed peak (after the issue). Peak ratio = forecast peak / observed peak; timing error = forecast minus
observed peak time (negative: early; 6-hour resolution). An event counts for a lead only if every model has the whole window, so all are scored alike.
"edge" = share of events whose forecast peak falls on the first or last step of the window (no clear forecast peak inside it).
Run: python meeting_tva/scripts/peaks.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RES, FIG = REPO / "meeting_tva/results", REPO / "meeting_tva/figures"
HALF = 48  # hours searched either side of the observed peak
z = np.load("/data/tva_data/models/tva_meeting/aligned.npz", allow_pickle=True)
names = list(z["stations"].astype(str))
st = pd.read_csv(RES / "stations.csv")
used = list(pd.read_csv(RES / "r4_per_gauge.csv").station)
it = pd.DatetimeIndex(z["issue_time"])
obs = z["truth"].astype(float)
MODELS = ["TVA", "GNN", "GNN_tvagefs", "LSTM", "NWM"]
F = {m: z[m].astype(float) for m in MODELS}
tt = pd.DatetimeIndex((it.values[:, None] + (np.arange(4) * 6).astype("timedelta64[h]")[None]).ravel())
rows = []
for name in used:
    g = names.index(name)
    q99 = float(st.set_index("station").q99[name])
    s = pd.Series(obs[:, :4, g].ravel(), index=tt).dropna()
    s = s[~s.index.duplicated()]
    peaks = []
    for t, v in s[s >= q99].sort_values(ascending=False).items():
        if all(abs((t - p).total_seconds()) > 5 * 86400 for p, _ in peaks):
            peaks.append((t, v))
    for tp, vp in peaks:
        for d in (0, 1, 2, 3):
            issue = tp.normalize() - pd.Timedelta(days=d)
            i = it.get_indexer([issue])[0]
            if i < 0:
                continue
            valid = issue + pd.to_timedelta(np.arange(40) * 6, unit="h")
            win = np.flatnonzero(np.abs((valid - tp).total_seconds()) <= HALF * 3600)
            if not all(np.isfinite(F[m][i, win, g]).all() for m in MODELS):
                continue
            row = dict(station=name, peak_time=tp, peak_obs=float(vp), days_before=d)
            for m in MODELS:
                j = int(np.argmax(F[m][i, win, g]))
                row[f"ratio_{m}"] = float(F[m][i, win[j], g] / vp)
                row[f"timing_h_{m}"] = float((valid[win[j]] - tp).total_seconds() / 3600)
                row[f"edge_{m}"] = bool(j == 0 or j == len(win) - 1)
            rows.append(row)
ev = pd.DataFrame(rows)
ev.to_csv(RES / "s1_peak_events.csv", index=False)
rng = np.random.default_rng(0)
out = []
for d, e in ev.groupby("days_before"):
    for m in MODELS:
        r, t = e[f"ratio_{m}"], e[f"timing_h_{m}"]
        out.append(dict(days_before=d, model=m, events=len(e), gauges=e.station.nunique(), median_peak_pct=100 * r.median(),
                        within20_pct=100 * (np.abs(r - 1) <= 0.2).mean(), timing_within6_pct=100 * (t.abs() <= 6).mean(), median_abs_timing_h=t.abs().median(),
                        early_pct=100 * (t < -6).mean(), late_pct=100 * (t > 6).mean(), edge_pct=100 * e[f"edge_{m}"].mean()))
    # GNN minus TVA, per-gauge means, bootstrap over gauges (90%)
    per = e.assign(size=np.abs(e.ratio_GNN - 1) - np.abs(e.ratio_TVA - 1), time=e.timing_h_GNN.abs() - e.timing_h_TVA.abs()).groupby("station")[["size", "time"]].mean()
    for col, lab in (("size", "GNN-TVA abs peak error (share of peak)"), ("time", "GNN-TVA abs timing error (h)")):
        v = per[col].to_numpy()
        b = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
        out.append(dict(days_before=d, model=lab, events=len(e), gauges=len(v), diff=v.mean(), ci5=np.percentile(b, 5), ci95=np.percentile(b, 95)))
su = pd.DataFrame(out)
su.to_csv(RES / "s2_peak_summary.csv", index=False)
print(su.round(3).to_string(index=False))

# ---- figure ------------------------------------------------------------------------------------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E5E5", "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 200})
SHOW = [("TVA", "#1F3A5F", "TVA forecast"), ("GNN", "#C62828", "Our GNN"), ("GNN_tvagefs", "#8E24AA", "Our GNN with TVA's rain")]
LEADS = ["0–18 h", "24–42 h", "48–66 h", "72–90 h"]
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), gridspec_kw=dict(wspace=0.3))
for ax, col, title, ylab in ((axes[0], "median_peak_pct", "Peak size", "Median forecast peak (% of observed)"),
                             (axes[1], "timing_within6_pct", "Peak timing", "Events with peak within ±6 h (%)")):
    for k, (m, c, lab) in enumerate(SHOW):
        v = su[su.model == m].sort_values("days_before")[col].to_numpy()
        x = np.arange(4) + (k - 1) * 0.27
        ax.bar(x, v, width=0.26, color=c, label=lab)
        for xx, vv in zip(x, v):
            ax.text(xx, vv + 1, f"{vv:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(LEADS, fontsize=10)
    ax.set_xlabel("How far ahead the peak is")
    ax.set_title(title)
    ax.set_ylabel(ylab)
    ax.set_ylim(0, 100)
axes[0].axhline(100, color="black", lw=0.8)
axes[0].legend(loc="upper right", fontsize=9.5)
ax = axes[2]
e = ev[ev.days_before == 1]
bins = np.arange(-51, 52, 6)
centres = bins[:-1] + 3
for m, c, lab in SHOW[:2]:
    h = np.histogram(e[f"timing_h_{m}"], bins=bins)[0] / len(e) * 100
    ax.plot(centres, h, "o-", color=c, lw=2.0, ms=3.5, label=lab)
ax.axvline(0, color="black", lw=0.8)
ax.set_xticks([-48, -24, 0, 24, 48])
ax.set_xlabel("Timing error (h): early ← 0 → late")
ax.set_ylabel("Share of events (%)")
ax.set_title("Timing error, peak 24–42 h ahead")
ax.legend(loc="upper right", fontsize=9.5)
fig.savefig(FIG / "p0_peaks.png", bbox_inches="tight", pad_inches=0.08)
print("figure written")

"""TVA meeting analysis: when is TVA's forecast better and when is ours? Reads /data/tva_data/models/tva_meeting/aligned.npz
(build_data.py) and meeting_tva/results/stations.csv; writes CSV tables to meeting_tva/results/.

Gauges: TVA headwater gauges in our catalog with a training-period record (flow thresholds) and at least 100 common values at 24 h.
Core comparison mask: an (issue, lead, gauge) value counts only when the observation and TVA, GNN, LSTM, NWM and persistence all
have a value, so every model is scored on identical values. Extra series (GNN never saw the gauge, GNN with observed rain, GNN with
TVA's rain) are each compared with TVA and the GNN on their own common mask.
Lead windows: day 1 (6-24 h), days 2-3 (30-72 h), days 4-5 (78-120 h), days 6-10 (126-240 h).
Flow classes from each gauge's training-period (2000-2018) six-hour flows: below the median, median to 90th percentile, 90th-99th,
above the 99th. Statistics: gauge-level bootstrap (2,000 resamples, seed 0) of the mean paired difference, 90% intervals.
Blend: per lead, one weight w (0-1) for w * GNN + (1 - w) * TVA, fitted by least squares on flows scaled by each gauge's 90th
percentile, on issues before 2023 only, and scored on 2023-2025 issues only (no test data used to fit).
Run: python meeting_tva/scripts/analysis.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "meeting_tva/results"
z = np.load("/data/tva_data/models/tva_meeting/aligned.npz", allow_pickle=True)
st = pd.read_csv(RES / "stations.csv")
names = z["stations"].astype(str)
assert list(names) == list(st.station)
it = pd.DatetimeIndex(z["issue_time"])
obs = z["truth"].astype(float)
CORE = ["TVA", "GNN", "LSTM", "NWM", "PERSIST"]
EXTRA = [k for k in ("GNN_unseen", "GNN_obsrain", "GNN_tvarain", "GNN_tvagefs") if k in z.files]
F = {k: z[k].astype(float) for k in CORE + EXTRA}
LEAD = 6 * (np.arange(40) + 1)
WIN = {"day 1": (6, 24), "days 2-3": (30, 72), "days 4-5": (78, 120), "days 6-10": (126, 240)}
widx = {w: np.flatnonzero((LEAD >= a) & (LEAD <= b)) for w, (a, b) in WIN.items()}
rng = np.random.default_rng(0)

mask = np.isfinite(obs)
for k in CORE:
    mask &= np.isfinite(F[k])
keep = (mask[:, 3].sum(0) >= 100) & np.isfinite(st.q90.to_numpy())
print("gauges kept:", int(keep.sum()), "of", len(names), "| dropped:", list(names[~keep]))
obs, mask = obs[:, :, keep], mask[:, :, keep]
F = {k: v[:, :, keep] for k, v in F.items()}
st = st[keep].reset_index(drop=True)
rain = {k: z[k][:, :, keep].astype(float) for k in ("RAIN_TVA_FC", "RAIN_TVA_OBS", "RAIN_GEFS")}
NG = int(keep.sum())
q50, q90, q99 = (st[c].to_numpy() for c in ("q50", "q90", "q99"))


def nse(f, o, m):
    """[lead, gauge] NSE over the values in mask m (NaN with fewer than 30 values)."""
    n = m.sum(0)
    oo = np.where(m, o, 0.0)
    ff = np.where(m, f, 0.0)
    mo = oo.sum(0) / np.maximum(n, 1)
    var = (np.where(m, (o - mo) ** 2, 0.0)).sum(0)
    err = (np.where(m, (f - o) ** 2, 0.0)).sum(0)
    out = 1 - err / var
    return np.where((n >= 30) & (var > 0), out, np.nan)


def kge(f, o, m):
    n = np.maximum(m.sum(0), 1)
    oo, ff = np.where(m, o, 0.0), np.where(m, f, 0.0)
    mo, mf = oo.sum(0) / n, ff.sum(0) / n
    so = np.sqrt(np.where(m, (o - mo) ** 2, 0).sum(0) / n)
    sf = np.sqrt(np.where(m, (f - mf) ** 2, 0).sum(0) / n)
    r = (np.where(m, (o - mo) * (f - mf), 0).sum(0) / n) / (so * sf)
    out = 1 - np.sqrt((r - 1) ** 2 + (sf / so - 1) ** 2 + (mf / mo - 1) ** 2)
    return np.where(m.sum(0) >= 30, out, np.nan)


def boot(d):
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, len(d), (2000, len(d)))
    b = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(b, 5)), float(np.percentile(b, 95))


def window(x, w):
    with np.errstate(all="ignore"):
        return np.nanmean(x[widx[w]], axis=0)


# ---- 1. skill by lead on the core mask -----------------------------------------------------------------------------------------------
N = {k: nse(F[k], obs, mask) for k in CORE}
K = {k: kge(F[k], obs, mask) for k in CORE}
rows = []
for k in CORE:
    for li in range(40):
        rows.append(dict(model=k, lead_h=int(LEAD[li]), median_nse=float(np.nanmedian(N[k][li])), median_kge=float(np.nanmedian(K[k][li])), n=NG))
pd.DataFrame(rows).to_csv(RES / "r1_skill_by_lead.csv", index=False)
rows = []
for k in ["GNN", "LSTM", "NWM", "PERSIST"]:
    for li in range(40):
        d = N[k][li] - N["TVA"][li]
        mean, lo, hi = boot(d)
        rows.append(dict(model=k, lead_h=int(LEAD[li]), mean_diff_vs_tva=mean, ci5=lo, ci95=hi, median_diff=float(np.nanmedian(d)),
                         pct_gauges_better=float(np.mean(d[np.isfinite(d)] > 0) * 100)))
pd.DataFrame(rows).to_csv(RES / "r2_diff_vs_tva_by_lead.csv", index=False)
rows = []
for w in WIN:
    row = dict(window=w, n=NG)
    for k in CORE:
        row[f"nse_{k}"] = float(np.nanmedian(window(N[k], w)))
        row[f"kge_{k}"] = float(np.nanmedian(window(K[k], w)))
    for k in ("GNN", "LSTM", "NWM"):
        d = window(N[k], w) - window(N["TVA"], w)
        row[f"{k}_minus_TVA"], row[f"{k}_minus_TVA_ci5"], row[f"{k}_minus_TVA_ci95"] = boot(d)
        row[f"{k}_better_gauges"] = int((d > 0).sum())
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(RES / "r3_summary_by_window.csv", index=False)
print(summary[["window", "nse_TVA", "nse_GNN", "nse_LSTM", "nse_NWM", "nse_PERSIST", "GNN_minus_TVA", "GNN_minus_TVA_ci5", "GNN_minus_TVA_ci95", "GNN_better_gauges"]].round(3).to_string())

# ---- 2. gauge by gauge ------------------------------------------------------------------------------------------------------------------
rows = []
for g in range(NG):
    row = st.loc[g, ["station", "usgs_id", "lat", "lon", "area_km2", "elev_m", "forest_pct"]].to_dict()
    o = obs[:, 0, g][mask[:, 0, g]]
    row["mean_flow"] = float(np.nanmean(o))
    for w in WIN:
        for k in ("TVA", "GNN", "LSTM", "NWM"):
            row[f"{w}|{k}"] = float(window(N[k], w)[g])
        row[f"{w}|winner"] = max(("TVA", "GNN"), key=lambda k: row[f"{w}|{k}"])
    rows.append(row)
pg = pd.DataFrame(rows)
pg.to_csv(RES / "r4_per_gauge.csv", index=False)
cor = []
for w in WIN:
    d = pg[f"{w}|GNN"] - pg[f"{w}|TVA"]
    for a in ("area_km2", "elev_m", "forest_pct", "mean_flow"):
        cor.append(dict(window=w, attribute=a, spearman=float(pd.Series(d).corr(pg[a], method="spearman"))))
pd.DataFrame(cor).to_csv(RES / "r4b_gain_vs_attributes.csv", index=False)

# ---- 3. flow classes and flood thresholds (pooled over gauges, flows scaled by each gauge's 90th percentile) -------------------------
cls = {"low (< median)": (None, q50), "normal (median-90th)": (q50, q90), "high (90th-99th)": (q90, q99), "flood (> 99th)": (q99, None)}
rows = []
for c, (lo, hi) in cls.items():
    sel = mask.copy()
    if lo is not None:
        sel &= obs >= lo[None, None]
    if hi is not None:
        sel &= obs < hi[None, None]
    for w in WIN:
        sw = np.zeros_like(sel)
        sw[:, widx[w]] = sel[:, widx[w]]
        o = (obs / q90[None, None])[sw]
        row = dict(flow_class=c, window=w, values=int(sw.sum()))
        for k in ("TVA", "GNN", "LSTM", "NWM"):
            f = (F[k] / q90[None, None])[sw]
            row[f"rel_bias_{k}"] = float((f.sum() - o.sum()) / o.sum())
            row[f"rel_mae_{k}"] = float(np.abs(f - o).sum() / o.sum())
        rows.append(row)
pd.DataFrame(rows).to_csv(RES / "r5_flow_classes.csv", index=False)
rows = []
for tag, thr in (("90th", q90), ("99th", q99)):
    for li in range(40):
        m = mask[:, li]
        oe = (obs[:, li] >= thr[None]) & m
        row = dict(threshold=tag, lead_h=int(LEAD[li]), observed_exceedances=int(oe.sum()))
        for k in ("TVA", "GNN", "LSTM", "NWM"):
            fe = (F[k][:, li] >= thr[None]) & m
            hit, miss, fa = (oe & fe).sum(), (oe & ~fe).sum(), (~oe & fe).sum()
            row[f"pod_{k}"] = hit / max(hit + miss, 1)
            row[f"far_{k}"] = fa / max(hit + fa, 1)
            row[f"csi_{k}"] = hit / max(hit + miss + fa, 1)
        rows.append(row)
pd.DataFrame(rows).to_csv(RES / "r6_threshold_skill.csv", index=False)

# ---- 4. flood events: peak size and timing, forecasts issued 1, 2, 3 and 5 days before the peak ----------------------------------------
day0 = it.normalize()
series_t = (it.values[:, None] + (np.arange(4) * 6).astype("timedelta64[h]")[None]).ravel()
rows = []
for g in range(NG):
    s = pd.Series(obs[:, :4, g].ravel(), index=pd.DatetimeIndex(series_t)).dropna()
    s = s[~s.index.duplicated()]
    big = s[s >= q99[g]]
    peaks = []
    for t, v in big.sort_values(ascending=False).items():
        if all(abs((t - p).total_seconds()) > 5 * 86400 for p, _ in peaks):
            peaks.append((t, v))
    for tp, vp in peaks:
        for d in (1, 2, 3, 5):
            issue = (tp - pd.Timedelta(days=d)).normalize()
            i = it.get_indexer([issue])[0]
            if i < 0:
                continue
            valid = issue + pd.to_timedelta(np.arange(40) * 6, unit="h")
            win = np.abs((valid - tp).total_seconds()) <= 36 * 3600
            row = dict(station=st.station[g], peak_time=tp, peak_obs=float(vp), days_before=d)
            ok = True
            for k in ("TVA", "GNN", "LSTM", "NWM"):
                f = F[k][i, :, g]
                if not np.isfinite(f[win]).all():
                    ok = False
                    break
                j = np.flatnonzero(win)[np.nanargmax(f[win])]
                row[f"peak_ratio_{k}"] = float(f[j] / vp)
                row[f"timing_h_{k}"] = float((valid[j] - tp).total_seconds() / 3600)
            if ok:
                rows.append(row)
ev = pd.DataFrame(rows)
ev.to_csv(RES / "r7_flood_events.csv", index=False)
evs = []
for d, e in ev.groupby("days_before"):
    row = dict(days_before=d, events=len(e), gauges=e.station.nunique())
    for k in ("TVA", "GNN", "LSTM", "NWM"):
        row[f"median_peak_ratio_{k}"] = float(e[f"peak_ratio_{k}"].median())
        row[f"within20pct_{k}"] = float((np.abs(e[f"peak_ratio_{k}"] - 1) <= 0.2).mean() * 100)
        row[f"median_abs_timing_h_{k}"] = float(e[f"timing_h_{k}"].abs().median())
    row["gnn_closer_peak_pct"] = float((np.abs(e.peak_ratio_GNN - 1) < np.abs(e.peak_ratio_TVA - 1)).mean() * 100)
    evs.append(row)
pd.DataFrame(evs).to_csv(RES / "r7b_flood_event_summary.csv", index=False)
print(pd.DataFrame(evs).round(2).to_string())

# ---- 5. season ---------------------------------------------------------------------------------------------------------------------------
cool = np.isin(it.month, [11, 12, 1, 2, 3, 4])
rows = []
for name, sel in (("cool season (Nov-Apr)", cool), ("warm season (May-Oct)", ~cool)):
    m = mask & sel[:, None, None]
    n_ = {k: nse(F[k], obs, m) for k in ("TVA", "GNN", "LSTM", "NWM")}
    for w in WIN:
        row = dict(season=name, window=w)
        for k in n_:
            row[f"nse_{k}"] = float(np.nanmedian(window(n_[k], w)))
        row["GNN_minus_TVA"], row["ci5"], row["ci95"] = boot(window(n_["GNN"], w) - window(n_["TVA"], w))
        rows.append(row)
pd.DataFrame(rows).to_csv(RES / "r8_season.csv", index=False)

# ---- 6. rain: how good is each rain forecast, and is TVA's lead in wet or dry weather? -------------------------------------------------
ro = rain["RAIN_TVA_OBS"]
rows = []
for d in range(10):
    sl = slice(4 * d, 4 * d + 4)
    o24 = ro[:, sl].sum(1)
    for k in ("RAIN_TVA_FC", "RAIN_GEFS"):
        f24 = rain[k][:, sl].sum(1)
        m = np.isfinite(o24) & np.isfinite(f24) & np.isfinite(ro[:, sl]).all(1)
        heavy = m & (o24 >= 25)
        rows.append(dict(source="TVA forecast rain" if k == "RAIN_TVA_FC" else "GEFS rain", day=d + 1, values=int(m.sum()),
                         mae_mm=float(np.abs(f24 - o24)[m].mean()), bias_mm=float((f24 - o24)[m].mean()), corr=float(np.corrcoef(f24[m], o24[m])[0, 1]),
                         heavy_days=int(heavy.sum()), heavy_ratio=float(f24[heavy].sum() / o24[heavy].sum()) if heavy.any() else np.nan))
pd.DataFrame(rows).to_csv(RES / "r9_rain_forecast_quality.csv", index=False)
r72 = ro[:, :12].sum(1)  # observed basin rain in the 72 h after the issue
wet = (r72 >= 25) & np.isfinite(r72)
dry = (r72 < 5) & np.isfinite(r72)
rows = []
for name, sel in (("wet: >= 25 mm in the next 72 h", wet), ("dry: < 5 mm in the next 72 h", dry)):
    m = mask & sel[:, None, :]
    n_ = {k: nse(F[k], obs, m) for k in ("TVA", "GNN")}
    for w in WIN:
        mse = {k: np.where(m, (F[k] - obs) ** 2, np.nan) for k in ("TVA", "GNN")}
        ratio = np.nanmean(mse["GNN"][:, widx[w]], axis=(0, 1)) / np.nanmean(mse["TVA"][:, widx[w]], axis=(0, 1))
        rows.append(dict(weather=name, window=w, issue_gauge_pairs=int(sel.sum()), median_mse_ratio_GNN_over_TVA=float(np.nanmedian(ratio)),
                         gauges_GNN_lower_error=int((ratio < 1).sum()), gauges=int(np.isfinite(ratio).sum())))
pd.DataFrame(rows).to_csv(RES / "r10_wet_dry.csv", index=False)

# ---- 7. extra GNN runs against TVA, each on its own common mask -------------------------------------------------------------------------
rows = []
for k in EXTRA:
    m = mask & np.isfinite(F[k])
    n_ = {x: nse(F[x], obs, m) for x in ("TVA", "GNN", k)}
    for li in range(40):
        rows.append(dict(series=k, lead_h=int(LEAD[li]), **{f"median_nse_{x}": float(np.nanmedian(v[li])) for x, v in n_.items()},
                         gauges=int(np.isfinite(n_[k][li]).sum())))
pd.DataFrame(rows).to_csv(RES / "r11_extra_runs.csv", index=False)
rows = []
for k in EXTRA:
    m = mask & np.isfinite(F[k])
    nk, nt = nse(F[k], obs, m), nse(F["TVA"], obs, m)
    for w in WIN:
        d = window(nk, w) - window(nt, w)
        mean, lo, hi = boot(d)
        rows.append(dict(series=k, window=w, nse_series=float(np.nanmedian(window(nk, w))), nse_TVA=float(np.nanmedian(window(nt, w))),
                         minus_TVA=mean, ci5=lo, ci95=hi, gauges_better=int((d > 0).sum()), gauges=int(np.isfinite(d).sum())))
pd.DataFrame(rows).to_csv(RES / "r11b_extra_runs_by_window.csv", index=False)

# ---- 8. blend of TVA and GNN (fit before 2023, score 2023-2025) ---------------------------------------------------------------------------
train = (it < pd.Timestamp("2023-01-01"))[:, None, None] & mask
test = (it >= pd.Timestamp("2023-01-01"))[:, None, None] & mask
o_s, t_s, g_s = obs / q90, F["TVA"] / q90, F["GNN"] / q90
wts = []
for li in range(40):
    m = train[:, li]
    a = (g_s[:, li] - t_s[:, li])[m]
    b = (o_s[:, li] - t_s[:, li])[m]
    wts.append(float(np.clip((a * b).sum() / (a * a).sum(), 0, 1)))
wts = np.array(wts)
BL = wts[None, :, None] * F["GNN"] + (1 - wts[None, :, None]) * F["TVA"]
nb = {"TVA": nse(F["TVA"], obs, test), "GNN": nse(F["GNN"], obs, test), "Blend": nse(BL, obs, test)}
rows = []
for li in range(40):
    d = nb["Blend"][li] - nb["TVA"][li]
    mean, lo, hi = boot(d)
    rows.append(dict(lead_h=int(LEAD[li]), weight_GNN=wts[li], **{f"median_nse_{k}": float(np.nanmedian(v[li])) for k, v in nb.items()},
                     blend_minus_tva=mean, ci5=lo, ci95=hi, pct_gauges_blend_better=float(np.mean(d[np.isfinite(d)] > 0) * 100)))
bl = pd.DataFrame(rows)
bl.to_csv(RES / "r12_blend.csv", index=False)
print(bl.iloc[[0, 3, 7, 11, 19, 39]].round(3).to_string())
np.savez_compressed("/data/tva_data/models/tva_meeting/blend.npz", weights=wts, blend=BL.astype(np.float32))
print("done; gauges", NG)

# ================================================================================================ lead-hour detail (added for the second deck)
# ---- 9. wet / dry and season at every lead: median over gauges of MSE(GNN) / MSE(TVA) and NSE difference ----------------------------------
rows = []
for name, sel in (("wet", wet), ("dry", dry)):
    m = mask & sel[:, None, :]
    mse = {k: np.nanmean(np.where(m, (F[k] - obs) ** 2, np.nan), axis=0) for k in ("TVA", "GNN")}  # [lead, gauge]
    for li in range(40):
        r_ = mse["GNN"][li] / mse["TVA"][li]
        rows.append(dict(weather=name, lead_h=int(LEAD[li]), median_mse_ratio=float(np.nanmedian(r_)), gauges_gnn_lower=int((r_ < 1).sum())))
pd.DataFrame(rows).to_csv(RES / "r13_wet_dry_by_lead.csv", index=False)
rows = []
for name, sel in (("cool", cool), ("warm", ~cool)):
    m = mask & sel[:, None, None]
    d_ = nse(F["GNN"], obs, m) - nse(F["TVA"], obs, m)
    for li in range(40):
        mean, lo, hi = boot(d_[li])
        rows.append(dict(season=name, lead_h=int(LEAD[li]), mean_diff=mean, ci5=lo, ci95=hi))
pd.DataFrame(rows).to_csv(RES / "r14_season_by_lead.csv", index=False)

# ---- 10. gauge x lead difference (heat map) -------------------------------------------------------------------------------------------------
dg = N["GNN"] - N["TVA"]  # [lead, gauge]
pd.DataFrame(dg.T, columns=[f"{h}h" for h in LEAD]).assign(station=st.station, area_km2=st.area_km2).to_csv(RES / "r15_gauge_by_lead.csv", index=False)

# ---- 11. KGE parts by lead: correlation, variability ratio, bias ratio --------------------------------------------------------------------------
rows = []
for k in ("TVA", "GNN", "LSTM", "NWM"):
    f, m = F[k], mask
    nn = np.maximum(m.sum(0), 1)
    oo, ff = np.where(m, obs, 0.0), np.where(m, f, 0.0)
    mo, mf = oo.sum(0) / nn, ff.sum(0) / nn
    so = np.sqrt(np.where(m, (obs - mo) ** 2, 0).sum(0) / nn)
    sf = np.sqrt(np.where(m, (f - mf) ** 2, 0).sum(0) / nn)
    r_ = (np.where(m, (obs - mo) * (f - mf), 0).sum(0) / nn) / (so * sf)
    for li in range(40):
        rows.append(dict(model=k, lead_h=int(LEAD[li]), r=float(np.nanmedian(r_[li])), alpha=float(np.nanmedian((sf / so)[li])), beta=float(np.nanmedian((mf / mo)[li]))))
pd.DataFrame(rows).to_csv(RES / "r16_kge_parts_by_lead.csv", index=False)

# ---- 12. measured levers for the plan slide: lead-window NSE (median over gauges) on each lever's own common values -------------------------
rows = []
lev = {"GNN (now, GEFS rain)": ("GNN", mask), "GNN + TVA rain days 1-3": ("GNN_tvagefs", mask & np.isfinite(F.get("GNN_tvagefs", obs * np.nan))),
       "GNN + observed rain (ceiling)": ("GNN_obsrain", mask & np.isfinite(F["GNN_obsrain"])), "TVA": ("TVA", mask)}
for lab, (k, m) in lev.items():
    if k not in F:
        continue
    n_ = nse(F[k], obs, m)
    for w in WIN:
        rows.append(dict(lever=lab, window=w, median_nse=float(np.nanmedian(window(n_, w)))))
tst = (it >= pd.Timestamp("2023-01-01"))[:, None, None] & mask
for lab, arr in (("Blend of GNN and TVA (2023-2025)", BL), ("TVA (2023-2025)", F["TVA"]), ("GNN (2023-2025)", F["GNN"])):
    n_ = nse(arr, obs, tst)
    for w in WIN:
        rows.append(dict(lever=lab, window=w, median_nse=float(np.nanmedian(window(n_, w)))))
pd.DataFrame(rows).to_csv(RES / "r17_levers.csv", index=False)
print("lead-hour tables written")

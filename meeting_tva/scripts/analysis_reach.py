"""TVA meeting, reach level: what a distributed (every-reach) model gives that forecasts at gauges cannot. Reads only saved outputs; writes
meeting_tva/results/q*.csv.

q1 coverage: reaches, the 128 USGS gauges of the study catalog and the 29 TVA stations used, by drainage-area class.
q2 reach skill against the NWM v3.0 retrospective (from the paper's every-reach evaluation, reports/section5/s5_7_every_reach.csv): GNN, LSTM
   and NWM forecast, days 1-5. Caveat: the GNN was pretrained on the retrospective, so it is favoured; the NWM forecast is the same model family.
q3 skill at gauges a model never saw, against USGS observations (paper protocols: random hold-out n = 98, blocked basins n = 29), from
   reports/section5/s5_2_lead_curves.csv.
q4 "forecasts only at gauges": at each random hold-out gauge, the forecast of the nearest other gauge that its fold model could see (distance
   between gauge locations; drainage-area ratio 0.25-4), scaled by the drainage-area ratio, against the GNN's own forecast for that reach (fold
   model that never saw the gauge) and the NWM forecast. Donor forecasts are the all-gauge GNN's forecasts at the donor gauge (this model was
   trained with every gauge, which can only favour the transfer). Same values for all three; NSE per gauge and lead; bootstrap over gauges.
q5 the March 2021 flood at every reach (reach_event.npz): forecast issued 27 Mar 2021 00 UTC; peak flow in the first 72 h at each reach for the
   GNN and the NWM forecast against the NWM retrospective; agreement by drainage-area class.
Run: python meeting_tva/scripts/analysis_reach.py
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import numpy as np
import pandas as pd

import v3_common as V

RES = REPO / "meeting_tva/results"
S5 = REPO / "reports/section5"
rng = np.random.default_rng(0)
EDGES, LABELS = [0, 5, 50, 500, 5000, np.inf], ["< 5", "5–50", "50–500", "500–5,000", "> 5,000"]

# ---- q1 coverage: the 128 USGS gauges of the study catalog and the 29 TVA stations used in the comparison ------------------------------
attrs = pd.read_csv(REPO / "figures/section3/basin_attributes.csv")
gtab = pd.read_csv(REPO / "figures/section3/gauge_table.csv", dtype={"usgs_id": str})
tvau = pd.read_csv(RES / "r4_per_gauge.csv")[["station", "lat", "lon", "area_km2"]]
assert len(gtab) == 128 and len(tvau) == 29 and set(tvau.station) <= set(gtab.gauge)
rows = []
for lo, hi, lab in zip(EDGES[:-1], EDGES[1:], LABELS):
    nr = int(((attrs.area_km2 >= lo) & (attrs.area_km2 < hi)).sum())
    ga = gtab.area_nhdplus_totdasqkm
    rows.append(dict(area_class=lab, reaches=nr, share_reaches=nr / len(attrs), usgs_gauges=int(((ga >= lo) & (ga < hi)).sum()),
                     tva_stations=int(((tvau.area_km2 >= lo) & (tvau.area_km2 < hi)).sum())))
q1 = pd.DataFrame(rows)
assert q1.usgs_gauges.sum() == 128 and q1.tva_stations.sum() == 29
q1.to_csv(RES / "q1_coverage.csv", index=False)
pd.DataFrame(dict(source=["USGS"] * 128 + ["TVA station"] * 29, id=list(gtab.usgs_id.str.zfill(8)) + list(tvau.station), comid=list(gtab.comid) + [np.nan] * 29,
                  lat=list(gtab.lat) + list(tvau.lat), lon=list(gtab.lon) + list(tvau.lon),
                  area_km2=list(gtab.area_nhdplus_totdasqkm) + list(tvau.area_km2))).to_csv(RES / "q1_gauge_locations.csv", index=False)
print(q1.to_string())
print("catalog gauges without coordinates:", int(gtab.lat.isna().sum()))

# ---- q2 reach skill (paper) and q3 held-out gauges (paper) -----------------------------------------------------------------------------------
er = pd.read_csv(S5 / "s5_7_every_reach.csv")
er = er[er.scope == "all reaches"][["area_km2", "reaches", "M0_scored", "M0_median_nse", "M0_share_nse_above_0", "LSTM_median_nse", "LSTM_share_nse_above_0",
                                     "NWM_median_nse", "NWM_share_nse_above_0"]]
er.to_csv(RES / "q2_reach_skill_by_area.csv", index=False)
lc = pd.read_csv(S5 / "s5_2_lead_curves.csv")
lc[lc.protocol.isin(["heldout", "blocked"]) & lc.model.isin(["M0", "LSTM", "NWM"])].to_csv(RES / "q3_unseen_gauges_by_lead.csv", index=False)

# ---- q4 transfer from the nearest gauge --------------------------------------------------------------------------------------------------------
ctx = V.Context()
truth, gnn_all = V.load_protocol("gauged", ("M0",))["M0"]
t_u, gnn_unseen = V.load_protocol("heldout", ("M0",))["M0"]
nwm_t, nwm = V.load_nwm()
gt = pd.read_csv(REPO / "figures/section3/gauge_table.csv", dtype={"usgs_id": str}).set_index("gauge")
names = ctx.names
lat = gt.reindex(names).lat.to_numpy(float)
lon = gt.reindex(names).lon.to_numpy(float)
area = ctx.area
fold = ctx.fold["heldout"]
scored_u = np.isfinite(V.scores(t_u, gnn_unseen)["nse"][3])
scored_g = np.isfinite(V.scores(truth, gnn_all)["nse"][3])
transfer = np.full_like(gnn_unseen, np.nan)
donors = []
for g in np.flatnonzero(scored_u & np.isfinite(lat)):
    w = ctx.withheld("heldout", fold[g])
    cand = np.flatnonzero(~w & scored_g & np.isfinite(lat) & (np.arange(len(names)) != g))
    ratio = area[g] / area[cand]
    cand, ratio = cand[(ratio >= 0.25) & (ratio <= 4)], ratio[(ratio >= 0.25) & (ratio <= 4)]
    if len(cand) == 0:
        continue
    dist = 6371 * np.hypot(np.radians(lat[cand] - lat[g]), np.radians(lon[cand] - lon[g]) * np.cos(np.radians(lat[g])))
    j = int(np.argmin(dist))
    d = cand[j]
    transfer[:, :, g] = gnn_all[:, :, d] * ratio[j]
    donors.append(dict(gauge=names[g], donor=names[d], distance_km=float(dist[j]), area_ratio=float(ratio[j])))
dn = pd.DataFrame(donors)
dn.to_csv(RES / "q4_donors.csv", index=False)
m = np.isfinite(t_u) & np.isfinite(gnn_unseen) & np.isfinite(transfer) & np.isfinite(nwm)
ser = {"GNN at the reach (never saw the gauge)": gnn_unseen, "Nearest gauge's forecast, area-scaled": transfer, "NWM forecast": nwm}
NS = {k: V.scores(np.where(m, t_u, np.nan), np.where(m, v, np.nan))["nse"] for k, v in ser.items()}
ok = np.all([np.isfinite(x[3]) for x in NS.values()], axis=0)
rows = []
for li in range(40):
    row = dict(lead_h=6 * (li + 1), gauges=int(ok.sum()))
    for k, x in NS.items():
        row[k] = float(np.nanmedian(x[li, ok]))
    d = NS["GNN at the reach (never saw the gauge)"][li, ok] - NS["Nearest gauge's forecast, area-scaled"][li, ok]
    b = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    row.update(gnn_minus_transfer=float(d.mean()), ci5=float(np.percentile(b, 5)), ci95=float(np.percentile(b, 95)), pct_gnn_better=float((d > 0).mean() * 100))
    rows.append(row)
q4 = pd.DataFrame(rows)
q4.to_csv(RES / "q4_transfer.csv", index=False)
print("donor distance km, median:", round(dn.distance_km.median(), 1), "| gauges:", int(ok.sum()))
print(q4.iloc[[0, 3, 7, 11, 19, 39]].round(3).to_string())

# ---- q5 the March 2021 flood at every reach ------------------------------------------------------------------------------------------------------
z = np.load("/data/tva_data/models/tva_meeting/reach_event.npz", allow_pickle=True)
i = list(z["issue"]).index("2021-03-27 00:00:00")
A = attrs.set_index("comid").reindex(z["comid"]).area_km2.to_numpy()
pk = {k: np.nanmax(z[k][i, :12], axis=0) for k in ("gnn", "nwm", "retro")}  # peak over the first 72 h
good = np.isfinite(pk["retro"]) & np.isfinite(pk["nwm"]) & np.isfinite(pk["gnn"]) & (pk["retro"] > 0) & (A > 0)
rows = []
for lo, hi, lab in list(zip(EDGES[:-1], EDGES[1:], LABELS)) + [(0, np.inf, "all")]:
    s = good & (A >= lo) & (A < hi)
    row = dict(area_class=lab, reaches=int(s.sum()))
    for k in ("gnn", "nwm"):
        r = pk[k][s] / pk["retro"][s]
        row[f"{k}_median_peak_ratio"] = float(np.median(r))
        row[f"{k}_within_30pct"] = float((np.abs(r - 1) <= 0.3).mean() * 100)
        row[f"{k}_spearman"] = float(pd.Series(pk[k][s]).corr(pd.Series(pk["retro"][s]), method="spearman"))
    rows.append(row)
q5 = pd.DataFrame(rows)
q5.to_csv(RES / "q5_event_reaches.csv", index=False)
print(q5.round(3).to_string())

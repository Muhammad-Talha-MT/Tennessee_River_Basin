"""TVA meeting (separate from the paper): one aligned data file for comparing TVA's issued forecasts with our models at TVA's
headwater gauges. Reads only saved outputs (nothing in the paper's code or results is changed).

Issues: the 1,917 daily 00Z test issues of the paper (2020-09-23 to 2025-12-22). Leads: 6-240 h; lead index k is the six-hour
interval [issue + 6k, issue + 6k + 6), which is TVA's value at lead 6(k+1) (TVA: six-hour mean ending at issue + lead).
Truth: USGS six-hour mean flow (the paper's truth). Series [issue, lead, station]:
  TVA            TVA's adjusted river-flow forecast (ADJUSTQ), 00Z issues only
  GNN            reach-scale GNN (M0), all-gauge model, gauge's recent flow visible (models/attr/eval_M0_s1, hydro+gefs)
  GNN_unseen     M0 fold model that never saw the gauge (eval_M0_s1, ungauged+gefs)
  LSTM           regional LSTM, all-gauge model (ladder_L4_s1_bench, lstm+gefs)
  NWM            NWM medium-range forecast; PERSIST persistence of the last observation
  GNN_obsrain    M0 with the realized AORC rain after the issue (eval_M0_s1_aorc, hydro+aorc): perfect-rain diagnostic
  GNN_tvarain    M0 with TVA's basin rain forecast at TVA basins (models/tva_meeting/M0_tva_rain), if that run exists
  GNN_tvagefs    the same run with TVA's rain to 72 h and GEFS after it
Rain [issue, lead, station] (basin mean, mm per six hours): RAIN_TVA_FC (TVA's forecast MAP), RAIN_TVA_OBS (TVA's observed MAP
on the valid interval), RAIN_GEFS (GEFSv12 control, area-weighted mean over the gauge's basin reaches).
Writes /data/tva_data/models/tva_meeting/aligned.npz.  Run: python meeting_tva/scripts/build_data.py
"""
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import numpy as np
import pandas as pd
import xarray as xr

import v3_common as V  # adds src/ to the path
from tva_flood.data import tva
from tva_flood.hydro import paths as P
from tva_flood.hydro.data import Arrays, Gauges, Network

OUT = P.ROOT / "models/tva_meeting"
A = V.A
g0 = np.load(A / "eval_M0_s1/forecasts_gauged.npz", allow_pickle=True)
stations = g0["stations"].astype(str)
issue_time = pd.DatetimeIndex(g0["time"])
step = g0["step"].astype(int)
methods = list(g0["methods"].astype(str))
truth = g0["truth"].astype(np.float32)
S = {"GNN": g0["values"][:, methods.index("hydro+gefs")], "NWM": g0["values"][:, methods.index("nwm")],
     "PERSIST": g0["values"][:, methods.index("persistence")]}
u0 = np.load(A / "eval_M0_s1/forecasts_ungauged.npz", allow_pickle=True)
S["GNN_unseen"] = u0["values"][:, 0]
ga = np.load(A / "eval_M0_s1_aorc/forecasts_gauged.npz", allow_pickle=True)
assert (pd.DatetimeIndex(ga["time"]) == issue_time).all()
S["GNN_obsrain"] = ga["values"][:, list(ga["methods"].astype(str)).index("hydro+aorc")]
S["LSTM"] = V.load_protocol("gauged", ("LSTM",))["LSTM"][1]
tr = P.ROOT / "models/tva_meeting/M0_tva_rain/gauges.npz"
if tr.exists():
    z = np.load(tr, allow_pickle=True)
    assert list(z["stations"].astype(str)) == list(stations)
    rows = pd.DatetimeIndex(z["time"]).get_indexer(issue_time)
    v = np.full(truth.shape, np.nan, np.float32)
    good = np.where(z["rain_ok"][:, None, :], z["tva_shown"], np.nan)
    v[rows >= 0] = good[rows[rows >= 0]]
    S["GNN_tvarain"] = v
    v2 = np.full(truth.shape, np.nan, np.float32)  # TVA's rain to 72 h, GEFS after it
    v2[rows >= 0] = np.where(z["rain_ok"][:, None, :], z["tva_gefs_shown"], np.nan)[rows[rows >= 0]]
    S["GNN_tvagefs"] = v2
    print("GNN_tvarain loaded:", int(np.isfinite(v[:, 3]).sum()), "issue-gauge values at 24 h")
else:
    print("GNN_tvarain: run not finished, left out")

# ---- TVA forecasts and TVA basin rain -------------------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    folder = tva.extract(P.ROOT / "raw/tva/TVA_headwater.zip", tmp)
    attrs = pd.read_csv(folder / tva.ATTRIBUTES)
    names = sorted(p.stem for p in (folder / "forecast").glob("*.nc"))
    tvas = [n for n in names if n in set(stations)]
    col = {n: int(np.flatnonzero(stations == n)[0]) for n in tvas}
    TVA = np.full(truth.shape, np.nan, np.float32)
    RF = np.full(truth.shape, np.nan, np.float32)
    RO = np.full(truth.shape, np.nan, np.float32)
    for n in tvas:
        with xr.open_dataset(folder / "forecast" / f"{n}.nc") as d:
            if "river_flow" not in d:
                continue
            ft = pd.DatetimeIndex(d.forecast_time.values)
            leads = list(d.lead_time.values.astype(int))
            idx = [leads.index(6 * (k + 1)) for k in range(40)]
            rows = issue_time.get_indexer(ft)
            ok = rows >= 0
            TVA[rows[ok], :, col[n]] = d.river_flow.values[ok][:, idx]
            RF[rows[ok], :, col[n]] = d.precipitation.values[ok][:, idx]
        with xr.open_dataset(folder / "observed" / f"{n}.nc") as d:
            pr = d.precipitation.to_series()
            pr = pr[~pr.index.duplicated()]
        valid = issue_time.values[:, None] + (np.arange(40) * 6).astype("timedelta64[h]")[None]  # start of each lead interval
        RO[:, :, col[n]] = pr.reindex(pd.DatetimeIndex(valid.ravel())).to_numpy().reshape(valid.shape)

# ---- GEFS basin-mean rain at the TVA gauges --------------------------------------------------------------------------------------
net = Network()
G = Gauges(net, Arrays().times)
assert list(np.array(G.names).astype(str)) == list(stations)
area = net.area.astype(float)
RG = np.full(truth.shape, np.nan, np.float32)
gefs_dir = P.PROCESSED / "rain_forecasts/gefs_operational_240"
months = sorted({t.strftime("%Y-%m") for t in issue_time})
basins = {n: np.asarray(G.basins[col[n]]) for n in tvas}
for mth in months:
    f = gefs_dir / f"{mth}.npz"
    if not f.exists():
        continue
    z = np.load(f, allow_pickle=True)
    assert (z["reach"] == net.ids).all()
    days = pd.DatetimeIndex(z["issue"].astype(str))
    rows = issue_time.normalize().get_indexer(days)
    rain = z["rain"].astype(np.float32)
    for n, b in basins.items():
        w = area[b] / area[b].sum()
        m = rain[:, :, b] @ w  # [day, lead]
        ok = rows >= 0
        RG[rows[ok], :, col[n]] = m[ok]

# ---- station table ---------------------------------------------------------------------------------------------------------------
gt = pd.read_csv(REPO / "figures/section3/gauge_table.csv", dtype={"usgs_id": str}).set_index("gauge")
nodes = pd.read_parquet(P.PROCESSED / "graph_candidate/nodes.parquet", columns=["comid", "totdasqkm"]).set_index("comid")
with xr.open_dataset(P.PROCESSED / "graph_candidate/static_core.nc") as d:
    f = list(d.static_feature.values.astype(str))
    elevws = d.static_values.values[:, f.index("elevws")].astype(float)
with xr.open_dataset(P.PROCESSED / "static/tennessee_landcover_2011.nc") as d:
    lf = list(d.static_feature.values.astype(str))
    lc = d.static_values.values.astype(float)
    forest = sum(lc[:, lf.index(k)] for k in ("pctmxfst2011ws", "pctdecid2011ws", "pctconif2011ws"))
tab = attrs.set_index("tva_nwsid")
rows = []
for n in tvas:
    g = col[n]
    r = G.reach[g]
    obs_train = G.observed[(Arrays().times < pd.Timestamp("2019-01-01")), g]
    rows.append(dict(station=n, index=g, usgs_id=gt.loc[n, "usgs_id"] if n in gt.index else "", name=str(tab.loc[n].get("station_name", "")) if n in tab.index else "",
                     lat=float(gt.loc[n, "lat"]) if n in gt.index else np.nan, lon=float(gt.loc[n, "lon"]) if n in gt.index else np.nan,
                     area_km2=float(nodes.totdasqkm.get(net.ids[r], np.nan)), elev_m=float(elevws[r]), forest_pct=float(forest[r]),
                     q50=float(np.nanpercentile(obs_train, 50)), q90=float(np.nanpercentile(obs_train, 90)), q99=float(np.nanpercentile(obs_train, 99)),
                     train_values=int(np.isfinite(obs_train).sum())))
table = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
idx = table["index"].to_numpy()
np.savez_compressed(OUT / "aligned.npz", stations=np.array(tvas), issue_time=issue_time.values, step=step, truth=truth[:, :, idx], TVA=TVA[:, :, idx],
                    RAIN_TVA_FC=RF[:, :, idx], RAIN_TVA_OBS=RO[:, :, idx], RAIN_GEFS=RG[:, :, idx], **{k: v[:, :, idx].astype(np.float32) for k, v in S.items()})
table.to_csv(REPO / "meeting_tva/results/stations.csv", index=False)
print(table.to_string())
print("TVA 00Z forecasts available (issue-gauge at 24 h):", int(np.isfinite(TVA[:, 3][:, idx]).sum()))

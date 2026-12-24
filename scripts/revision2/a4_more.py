"""A4 items 3, 4, 5: same-river check of the travel-time pairs, the 1,048 unscored headwater reaches, inflow at reaches without a polygon."""
from r2 import *
S5 = REPO / "reports/section5"
nd = pd.read_parquet(P.PROCESSED / "graph_candidate/nodes.parquet", columns=["comid", "gnis_name", "levelpathi", "totdasqkm", "areasqkm", "has_catchment", "in_nwm_v30", "divergence", "startflag", "ftype"]).set_index("comid").reindex(net.ids)
t = pd.read_csv(S5 / "s5_6_travel_times.csv", dtype={"usgs_id": str, "upstream_usgs_id": str})
ix = {u: i for i, u in enumerate(USGS)}
a = nd.iloc[[G.reach[ix[u]] for u in t.usgs_id]].reset_index()
b = nd.iloc[[G.reach[ix[u]] for u in t.upstream_usgs_id]].reset_index()
same = (a.levelpathi == b.levelpathi).to_numpy()
name = (a.gnis_name == b.gnis_name).to_numpy()
print("same NHDPlus level path", int(same.sum()), "same GNIS name", int(name.sum()), "of", len(t))
for k, m in (("all", np.ones(len(t), bool)), ("same level path", same), ("tributary", ~same)):
    print(k, int(m.sum()), "median h", t.travel_time_h_M0[m].median(), "km", t.river_km[m].median(), "n with time", int(t.travel_time_h_M0[m].notna().sum()))
print("without a main-path time:", t[t.travel_time_h_M0.isna()].to_string())
T = (t.travel_time_h_M0).to_numpy(); print("quantiles h", np.nanquantile(T, [0, .25, .5, .75, 1]).round(1), "< 6 h:", int((T < 6).sum()))

pr = pd.read_csv(S5 / "s5_perreach_nse.csv").set_index("comid").reindex(net.ids)
hw = pr.is_headwater.to_numpy(bool)
no = hw & pr.nse_M0.isna().to_numpy()
st = np.load(P.HYDRO / "reach_stats.npz")
z = np.load(V.A / "eval_M0_reach/reach_metrics.npz")
print("reach_metrics keys", z.files)
sub = nd[no]
print("unscored headwater:", len(sub), "| no polygon", int((~sub.has_catchment.astype(bool)).sum()), "| not in NWM", int((~sub.in_nwm_v30.astype(bool)).sum()), "| std < 1e-3", int((st["std_raw"][no] < 1e-3).sum()),
      "| divergence", sub.divergence.value_counts().to_dict(), "| mean NWM flow quantiles", np.nanquantile(st["mean_raw"][no], [0, .5, .9, 1]))
elev = [c for c in pr.columns if "elev" in c]
print("scored headwater without elevation", int((hw & ~no & pr[elev[0]].isna().to_numpy()).sum()))

w = np.load(WORK / "travel_M1_s1_f1.npz")
av = nd.has_catchment.to_numpy(bool)
q = w["inflow_observed"] * 1000 / 1  # l/s
print("no polygon", int((~av).sum()), "inflow l/s: no polygon median, max", np.median(q[~av]), q[~av].max(), "| with polygon median", np.median(q[av]), "| share of total inflow", q[~av].sum() / q.sum())
print("specific (mm/6h):", np.median(w["inflow_observed"][~av] * 21.6 / 0.01), "vs", np.median((w["inflow_observed"] * 21.6 / net.area)[av]))

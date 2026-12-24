"""A4: values of the consistency checks (numbers only; the answers are in reports/revision2_facts.md)."""
import r2
from r2 import *
S5 = REPO / "reports/section5"
sys.path.insert(0, str(REPO / "scripts/section5"))

print("== 1 aggregation")
cur = pd.read_csv(S5 / "s5_11_rain_source_curves.csv")
rows = []
for p in V.PROTOCOLS:
    data, sc, base = load(p)
    aorc = {}
    for m in ("M0", "LSTM"):
        per = V.days15(sc[m]["nse"])[base]
        c = cur[(cur.protocol == p) & (cur.model == m) & cur.lead_h.isin(V.DAYS15_H)]
        rows.append(dict(protocol=p, model=NAME[m], n=int(base.sum()), mean_of_lead_medians=V.days15_of_median(sc[m]["nse"], base), median_of_gauge_means=float(np.median(per)),
                         observed_rain_mean_of_lead_medians=c[c.rain == "aorc"].median_nse.mean(), forecast_check=c[c.rain == "gefs"].median_nse.mean()))
T = pd.DataFrame(rows)
s = pd.read_csv(S5 / "s5_11_rain_source_summary.csv").set_index("protocol")
T["observed_rain_median_of_gauge_means"] = [s.loc[r.protocol, f"median_nse_{'M0' if r.model == 'GNN' else 'LSTM'}_aorc"] for r in T.itertuples()]
T["gain_mean_of_lead_medians"] = T.observed_rain_mean_of_lead_medians - T.mean_of_lead_medians
CSV.mkdir(exist_ok=True)
T.to_csv(CSV / "a4_1_aggregation.csv", index=False)
print(T.round(3).T.to_string())
f = [np.load(V.A / d / "forecasts_gauged.npz", allow_pickle=True) for d in ("eval_M0_s1", "eval_M0_s1_aorc")]
print("same issues", np.array_equal(f[0]["step"], f[1]["step"]), "same truth/mask", np.array_equal(f[0]["truth"], f[1]["truth"], equal_nan=True))

print("== 3 travel-time pairs")
t = pd.read_csv(S5 / "s5_6_travel_times.csv", dtype={"usgs_id": str, "upstream_usgs_id": str})
ix = {u: i for i, u in enumerate(USGS)}
ok = t.travel_time_h_M0.notna()
print("pairs", len(t), "with a main-path travel time", int(ok.sum()), "medians", t.travel_time_h_M0.median(), t.river_km.median(), t.celerity_m_s_M0.median())
btw = [int((UPM[ix[a]] & UPM[:, ix[b]]).sum()) for a, b in zip(t.usgs_id, t.upstream_usgs_id)]
print("pairs with another catalog gauge between:", sum(x > 0 for x in btw), "| unique downstream", t.usgs_id.nunique(), "unique upstream", t.upstream_usgs_id.nunique())

print("== 4 headwater reaches")
pr = pd.read_csv(S5 / "s5_perreach_nse.csv")
hw = pr[pr.is_headwater]
no = hw[hw.nse_M0.isna()]
print("headwater", len(hw), "scored", int(hw.nse_M0.notna().sum()), "not", len(no), "headwater >= 50 km2:")
print(hw[hw.area_km2 >= 50].to_string())
st = np.load(P.HYDRO / "reach_stats.npz")
pos = pd.Index(net.ids).get_indexer(no.comid)
print("unscored: std_raw nan", int(np.isnan(st["std_raw"][pos]).sum()), "std<1e-3", int((st["std_raw"][pos] < 1e-3).sum()), "area quantiles", no.area_km2.quantile([0, .5, .9, 1]).tolist())
print("also NaN for LSTM / NWM:", int(no.nse_LSTM.isna().sum()), int(no.nse_NWM.isna().sum()))
allno = pr[pr.nse_M0.isna()]
print("all reaches scored", int(pr.nse_M0.notna().sum()), "unscored", len(allno))

print("== 5 no polygon")
g = np.load(next(P.PROCESSED.rglob("grid_and_node_order.npz")))
av = pd.Series(g["forcing_available"], index=g["node_comid"]).reindex(net.ids).to_numpy(bool)
print("no polygon", int((~av).sum()), "area", np.unique(net.area[~av])[:5], "in headwater", int(hw.comid.isin(net.ids[~av]).sum()), "of the unscored headwater", int(no.comid.isin(net.ids[~av]).sum()))
a = Arrays()
step = 4 * (pd.Timestamp("2022-03-01") - P.START).days
w, v = a.read("weather", step, step + 4), a.read("weather_valid", step, step + 4)
print("weather valid at them", v[:, ~av].any(), "weather values", np.unique(w[:, ~av])[:5])

print("== 6 zero variance")
sd = st["std_raw"]
print("NaN", int(np.isnan(sd).sum()), "zero", int((sd == 0).sum()), "< 0.01 m3/s", int((sd < 0.01).sum()), "of", len(sd))

print("== 7 reach folds")
fold = FOLD["heldout"]
at = np.zeros((net.n, 6), bool)
for i in range(G.count):
    if fold[i] > 0:
        at[G.basins[i], fold[i]] = True
nf = at.sum(1)
print("reaches in basins of gauges from 1/2/3/4/5 folds", np.bincount(nf, minlength=6))
rm = np.load(V.A / "eval_M0_reach/reach_metrics.npz")["reach_fold"]
print("reach_fold>0", int((rm > 0).sum()), "0", int((rm == 0).sum()), "-1", int((rm == -1).sum()), "fold 0 or -1 although inside a withheld gauge's basin", int(((rm <= 0) & (nf > 0)).sum()))

print("== 9 containing gauge")
for i, (o, b) in enumerate(splits.blocks(G, net), 1):
    ins = np.isin(G.reach, b)
    cont = np.flatnonzero(UPM[:, o] & ~ins)
    eva = load("blocked")[2] if i == 1 else eva
    print("block", i, USGS[o], "gauges inside", int(ins.sum()), "catalog gauges outside that contain it:", USGS[cont].tolist(), "scored", int((eva & ins).sum()))
_, _, base = load("heldout")
n_any = 0
el = 0
gauges_with = []
step = np.load(V.A / "eval_M0_s1/forecasts_ungauged.npz")["step"]
fin = np.vstack([np.zeros((1, G.count)), np.cumsum(np.isfinite(G.observed), 0)])
elig = fin[step] - fin[step - P.INNOVATION] >= 8
share = []
for i in np.flatnonzero(base):
    down = np.flatnonzero(UPM[:, i] & ~withheld("heldout", fold[i]))
    gauges_with.append(len(down) > 0)
    if len(down):
        share.append(elig[:, down].any(1).mean())
print("random hold-out: withheld evaluation gauges with a non-withheld gauge downstream", sum(gauges_with), "of", len(gauges_with), "; share of issues visible: median, min", np.median(share), np.min(share), "; never visible", int((np.array(share) == 0).sum()))
upv = np.array([len(visible_up("heldout", i)) > 0 for i in np.flatnonzero(base)])
print("cross: downstream only, upstream only, both, neither", [int(x.sum()) for x in (np.array(gauges_with) & ~upv, ~np.array(gauges_with) & upv, np.array(gauges_with) & upv, ~np.array(gauges_with) & ~upv)])

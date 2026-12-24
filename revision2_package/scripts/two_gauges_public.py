"""Public GAGES-II attributes of the two influential routing gauges, with their rank among the 98 random hold-out gauges."""
from r2 import *
D = Path("/data/tva_data/raw/camelsh/attributes/attributes")
x = None
for f, cols in (("Bas_Classif", None), ("HydroMod_Dams", ["NDAMS_2009", "MAJ_NDAMS_2009", "STOR_NOR_2009", "STOR_NID_2009", "RAW_DIS_NEAREST_MAJ_DAM"]), ("HydroMod_Other", ["CANALS_PCT", "FRESHW_WITHDRAWAL"]), ("Hydro", ["RUNAVE7100"])):
    t = pd.read_csv(D / f"attributes_gageii_{f}.csv", dtype={"STAID": str}, encoding="latin1")
    t = t.set_index(t.columns[0])
    t.index = t.index.astype(str).str.zfill(8)
    cols = [c for c in (cols or t.columns) if c in t.columns]
    x = t[cols] if x is None else x.join(t[cols])
_, sc, base = load("heldout")
i = np.flatnonzero(base)
y = x.reindex(USGS[i])
print("gauges with attributes", int(y.STOR_NOR_2009.notna().sum()), "of", len(i))
two = ["0351706800", "03597860"]
print(y.loc[two].T.to_string())
for c in ("STOR_NOR_2009", "RAW_DIS_NEAREST_MAJ_DAM", "FRESHW_WITHDRAWAL"):
    print(c, "median", y[c].median(), {g: f"rank {int((y[c] > y.loc[g, c]).sum()) + 1} from the top" for g in two})
truth = L = load("heldout")[0]["M0"][0]
q = np.nanmean(truth[:, 3], 0)[i] * 86400 * 365.25 / (AREA[i] * 1e6) * 1000
s = pd.Series(q, USGS[i])
print("observed runoff mm/yr: median", s.median(), {g: (round(s[g]), f"rank {int((s < s[g]).sum()) + 1} from the bottom") for g in two})
sd = pd.Series(np.nanstd(truth[:, 3], 0)[i] * 21.6 / AREA[i], USGS[i])
print("sd of flow, mm per 6 h: median", sd.median(), {g: (round(sd[g], 3), f"rank {int((sd < sd[g]).sum()) + 1} from the bottom") for g in two})
nse = pd.Series(V.days15(sc["M4"]["nse"])[i], USGS[i])
print("gauges with days 1-5 NSE < -1: GNN-Instant", nse[nse < -1].round(2).to_dict(), "GNN", pd.Series(V.days15(sc["M0"]["nse"])[i], USGS[i]).loc[lambda v: v < -1].round(2).to_dict())
gain = pd.Series((V.days15(sc["M1"]["nse"]) - V.days15(sc["M4"]["nse"]))[i], USGS[i])
print("rmse reduction by routing at 24 h, % :", {g: round(100 * (1 - np.sqrt((1 - sc["M1"]["nse"][3][list(USGS).index(g)]) / (1 - sc["M4"]["nse"][3][list(USGS).index(g)]))), 1) for g in two},
      "all gauges median", round(float(np.median(100 * (1 - np.sqrt((1 - sc["M1"]["nse"][3][i]) / (1 - sc["M4"]["nse"][3][i]))))), 1))
print("storage vs gain", spearman(y.STOR_NOR_2009.to_numpy(float), gain.to_numpy(), HUC[i]))

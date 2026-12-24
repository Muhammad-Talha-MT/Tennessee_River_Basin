"""A1 extra lines of the report: operators over all 98 gauges, change by group, sensitivity to the never-visible gauges."""
from r2 import *
data, sc, base = load("heldout")
z = [np.load(WORK / f"insertion_{r}.npz") for r in range(4)]
o = np.argsort(np.concatenate([d["step"] for d in z]))
flow = np.concatenate([d["flow"] for d in z])[o]
ops = z[0]["ops"].astype(str)
S = {k: V.scores(data["M0"][0], flow[:, j]) for j, k in enumerate(ops)}
T = pd.read_csv(CSV / "a1_a3_gauges.csv", dtype={"usgs_id": str})
ix = {u: i for i, u in enumerate(USGS)}
n40 = np.array([ix[u] for u in T.usgs_id])
ov, nv = T.overlap.to_numpy(), (T["class"] == "never visible").to_numpy()
g98 = np.flatnonzero(base)
f = lambda d, i: (lambda b: f"{b['mean']:+.3f} [{b['g5']:+.3f}, {b['g95']:+.3f}] HUC [{b['h5']:+.3f}, {b['h95']:+.3f}] better {int((d[i] > 0).sum())}/{len(i)}")(boot(d[i], HUC[i]))
for met in ("nse", "kge"):
    for k in ops:
        d = V.days15(S[k][met]) - V.days15(sc["M1"][met])
        print(met, k, "all 98 days 1-5:", f(d, g98), "| nested 40:", f(d, n40))
for lab, x in (("incremental - current", "incremental"), ("nearest - current", "nearest")):
    for l in (0, 1, 3, 7, "d"):
        D = S[x]["nse"] - S["current"]["nse"]
        d = V.days15(D) if l == "d" else D[l]
        print(lab, l, "| overlap 14:", f(d, n40[ov]), "| others:", np.nanmax(np.abs(d[n40[~ov]])))
D = S["current"]["nse"] - sc["M1"]["nse"]
E = S["incremental"]["nse"] - sc["M1"]["nse"]
for l in (0, 3):
    print("lead", 6 * (l + 1), "37 gauges, current", f(D[l], n40[~nv]))
print("days 1-5, overlap 14, median current", np.median(V.days15(D)[n40[ov]]), "incremental", f(V.days15(E), n40[ov]))
w = n40[ov & (T.usgs_id != "03461500").to_numpy()]
print("overlap without 03461500, days 1-5 current", f(V.days15(D), w))
print("area median overlap", T.area_km2[ov].median(), "others", T.area_km2[~ov].median())

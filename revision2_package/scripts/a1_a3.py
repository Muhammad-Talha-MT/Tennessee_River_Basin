"""A1 (nested visible gauges and the insertion operator) and A3 (insertion gain against gauge-to-gauge travel time).

Reads the saved forecasts and WORK/insertion_{0..3}.npz (infer_a.py insertion). Writes reports/revision2/a1_*.csv and a3_*.csv.
Fixed before looking at results: travel-time classes < 6, 6-12, 12-24, > 24 h, neighbours merged below 6 gauges; duration = last lead before the gain
first falls to zero or below, over all 40 leads (0 h if the gain at 6 h is not positive, 240 h if it never falls).
"""
import r2
from r2 import *
from scipy import stats as st

CSV.mkdir(exist_ok=True)
data, sc, base = load("heldout")
truth = data["M0"][0]
fold = FOLD["heldout"]
gs = np.flatnonzero(base)
vis = {i: visible_up("heldout", i) for i in gs}
nested = np.array([i for i in gs if len(vis[i])])
assert len(nested) == 40
pairs_on_path = {i: sum(UPM[h, g] for h in vis[i] for g in vis[i]) for i in nested}  # visible g upstream of visible h, both upstream of i
T = pd.DataFrame(dict(usgs_id=USGS[nested], huc8=HUC[nested], area_km2=AREA[nested], visible_upstream=[len(vis[i]) for i in nested],
                      nested_pairs=[pairs_on_path[i] for i in nested]))
T["overlap"] = T.nested_pairs > 0
print("== A1.2\n", T.visible_upstream.value_counts().sort_index().to_string(), "\nwith at least one nested pair:", int(T.overlap.sum()))
gain = sc["M0"]["nse"] - sc["M1"]["nse"]
ov = T.overlap.to_numpy()
LEADS = (np.arange(40) + 1) * 6


def by_group(d, groups, name):
    rows = []
    for label, ii in groups:
        for l in list(range(40)) + ["days 1-5"]:
            x = d[l, ii] if l != "days 1-5" else V.days15(d)[ii]
            rows.append(dict(analysis=name, group=label, lead_h=LEADS[l] if l != "days 1-5" else l, **boot(x, HUC[ii]), improved=int((x > 0).sum())))
    return pd.DataFrame(rows)


G3 = by_group(gain, [("with nested pair", nested[ov]), ("without nested pair", nested[~ov])], "A1.3")
G3.to_csv(CSV / "a1_3_gain_by_overlap.csv", index=False)
pick = [6, 12, 18, 24, 36, 48, 60, 72, 96, 120, 240, "days 1-5"]
print(G3[G3.lead_h.isin(pick)].drop(columns="analysis").round(3).to_string())
# difference of the two group means, HUC-8 bootstrap
for l in (0, 3, 7, "d"):
    x = V.days15(gain)[nested] if l == "d" else gain[l, nested]
    f = lambda i: x[i][ov[i]].mean() - x[i][~ov[i]].mean() if ov[i].any() and (~ov[i]).any() else np.nan
    print("with minus without, lead", l if l == "d" else LEADS[l], round(f(np.arange(40)), 4), boot_stat(f, HUC[nested]).round(4))

parts = [WORK / f"insertion_{r}.npz" for r in range(4)]
z = [np.load(p) for p in parts]
step = np.concatenate([d["step"] for d in z])
if len(step) != 1917:
    sys.exit(f"inference output incomplete ({len(step)} issues): A1.4 and A3 not run")
o = np.argsort(step)
ref = np.load(V.A / "eval_M0_s1/forecasts_ungauged.npz", allow_pickle=True)["step"]
assert np.array_equal(step[o], ref)
flow = np.concatenate([d["flow"] for d in z])[o]
tau = np.concatenate([d["tau_h"] for d in z])[o]
seen = np.concatenate([d["seen"] for d in z])[o]
ops, to_g, from_g = z[0]["ops"].astype(str), z[0]["to_g"], z[0]["from_g"]
eff = np.array([np.mean([any(UPM[h, g] for h in v for g in v) for v in (np.array(vis[i])[seen[t, fold[i] - 1][vis[i]]] for t in range(0, len(seen), 10))]) for i in nested])
T["share_issues_with_visible_nested_pair"] = eff
print("nested pair visible at the issue: any", int((eff > 0).sum()), "more than half of the issues", int((eff > 0.5).sum()))
S = {k: V.scores(truth, flow[:, j])["nse"] for j, k in enumerate(ops)}
dd = np.abs(S["current"] - sc["M0"]["nse"])[:, gs]
print("current operator against the published GNN: max |dNSE|", np.nanmax(dd))
out = []
for ref_name, R in (("GNN-noIns", sc["M1"]["nse"]), ("current operator", S["current"]), ("same weights, no insertion", S["off"])):
    for k in ops:
        for label, ii in (("nested 40", nested), ("with nested pair", nested[ov]), ("without nested pair", nested[~ov])):
            t = by_group(S[k] - R, [(label, ii)], "A1.4")
            out.append(t.assign(operator=k, reference=ref_name))
O = pd.concat(out)
O.to_csv(CSV / "a1_4_operators.csv", index=False)
for ref_name in ("GNN-noIns", "current operator"):
    q = O[(O.group == "nested 40") & (O.reference == ref_name) & O.lead_h.isin(pick)]
    print("\n== A1.4 minus", ref_name)
    print(q.assign(s=[f"{r['mean']:+.3f} [{r.g5:+.3f},{r.g95:+.3f}] h[{r.h5:+.3f},{r.h95:+.3f}]" for _, r in q.iterrows()]).pivot(index="lead_h", columns="operator", values="s").reindex(pick)[list(ops)].to_string())
q = O[(O.group == "with nested pair") & (O.reference == "GNN-noIns") & O.lead_h.isin(pick)]
print("\nwith nested pair only\n", q.pivot(index="lead_h", columns="operator", values="mean").reindex(pick)[list(ops)].round(3).to_string())

# ---- A3
near = np.full(len(nested), np.nan)
share = np.zeros(len(nested))
nearest_gauge = []
for n, i in enumerate(nested):
    p = np.flatnonzero((to_g == i) & np.isin(from_g, vis[i]))
    k = fold[i] - 1
    x = np.where(seen[:, k][:, from_g[p]], tau[:, k][:, p], np.inf)
    m = x.min(1)
    ok = np.isfinite(m)
    share[n] = ok.mean()
    if not ok.any():  # upstream gauges are not withheld but report no discharge in the test period: insertion never acts
        nearest_gauge.append("none")
        continue
    near[n] = m[ok].mean()
    nearest_gauge.append(USGS[from_g[p[np.bincount(x.argmin(1)[ok], minlength=len(p)).argmax()]]])
T["nearest_visible_usgs_id"], T["travel_time_h"], T["share_issues_visible"] = nearest_gauge, near, share
print("\n== A3 travel time quantiles", np.nanquantile(near, [0, .25, .5, .75, 1]).round(1), "gauges with a travel time", int(np.isfinite(near).sum()), "never visible", USGS[nested[share == 0]].tolist())
assert not (near == 0).any()
edges, names = [0, 6, 12, 24, np.inf], ["< 6 h", "6-12 h", "12-24 h", "> 24 h"]
n0 = np.histogram(near[np.isfinite(near)], edges)[0]
print("classes before merging", dict(zip(names, n0)))
groups = [[k] for k in range(4)]
while len(groups) > 1 and min(sum(n0[g]) for g in groups) < 6:  # smallest class joins its smaller neighbour
    s = [int(sum(n0[g])) for g in groups]
    k = int(np.argmin(s))
    nb = [j for j in (k - 1, k + 1) if 0 <= j < len(groups)]
    j = min(nb, key=lambda j: s[j])
    a, b = min(j, k), max(j, k)
    groups[a:b + 1] = [groups[a] + groups[b]]


def lab(g):
    lo, hi = edges[g[0]], edges[g[-1] + 1]
    return f"< {hi:g} h" if lo == 0 else f"> {lo:g} h" if np.isinf(hi) else f"{lo:g}-{hi:g} h"


cls = np.array([next((lab(g) for g in groups if edges[g[0]] <= t < edges[g[-1] + 1]), "never visible") for t in near])
T["class"] = cls
labels = [lab(g) for g in groups]
rows = []
for key, d in (("current", gain), ("incremental", S["incremental"] - sc["M1"]["nse"])):
    x = d[:, nested]
    neg = ~(x > 0)
    dur = np.where(neg.any(0), neg.argmax(0) * 6, 240).astype(float)
    dur[~np.isfinite(near)] = np.nan
    T[f"duration_h_{key}"] = dur
    print(f"\n{key}: duration quantiles", np.nanquantile(dur, [0, .25, .5, .75, 1]), "zero:", int((dur == 0).sum()), "| Spearman with travel time",
          spearman(near, dur, HUC[nested]))
    print("  6 h gain vs travel time", spearman(near, x[0], HUC[nested]), "\n  12 h", spearman(near, x[1], HUC[nested]))
    g = by_group(d, [(c, nested[cls == c]) for c in labels], "A3")
    g["operator"] = key
    rows.append(g)
    print(g[g.lead_h.isin([6, 12, 18, 24, 36, 48, 60, 72, "days 1-5"])].drop(columns="analysis").round(3).to_string())
    print("  median duration by class", {c: float(np.median(dur[cls == c])) for c in labels})
pd.concat(rows).to_csv(CSV / "a3_gain_by_travel_time.csv", index=False)
for l in (0, 1, 2, 3):
    T[f"gain_{LEADS[l]}h"] = gain[l, nested]
T["gain_days1_5"] = V.days15(gain)[nested]
T.to_csv(CSV / "a1_a3_gauges.csv", index=False)
print(T.drop(columns="huc8").round(3).to_string())

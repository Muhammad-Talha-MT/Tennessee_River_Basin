"""A2: routing gain (GNN-noIns minus GNN-Instant) against the representative upstream travel time over the 6 h step.

tau_i = sum_j w_ij tau_ij / sum_j w_ij, w_ij = f_ij x mean lateral inflow of reach j (observation-informed head), over every 10th test issue (192), from the
GNN-noIns model that forecast gauge i. Writes reports/revision2/a2_*.csv.
"""
import r2
from r2 import *
from multiprocessing import get_context


def run(fn, *args):
    return fn(*args)


CSV.mkdir(exist_ok=True)
CLS = [0, 0.5, 1, 2, 4, np.inf]
CN = ["< 0.5", "0.5-1", "1-2", "2-4", "> 4"]
FILES = {"heldout": "M1_s1_f{}", "blocked": "S1_M1_s1_b{}"}
CAP = 44 * 6
tab, cor, cla = [], [], []
for p in ("heldout", "blocked"):
    data, sc, base = load(p)
    ii = np.flatnonzero(base)
    f = FOLD[p]
    R = {}
    over = {}
    for k in np.unique(f[ii]):
        z = np.load(WORK / f"travel_{FILES[p].format(k)}.npz")
        assert len(z["steps"]) == 192
        for i in ii[f[ii] == k]:
            m = z["pair_gauge"] == i
            reach = z["pair_reach"][m]
            assert set(reach) == set(G.basins[i]) or np.isin(reach, G.basins[i]).all()
            for key, q in (("", "observed"), ("_sim", "sim")):
                w = z["pair_share"][m] * z[f"inflow_{q}"][reach]
                for par in ("learned", "untrained"):
                    t = z[f"tau_{par}_h"][m]
                    R.setdefault(par + key, {})[i] = np.average(t, weights=w) / 6
                    if not key:
                        R.setdefault(par + "_capped", {})[i] = np.average(np.minimum(t, CAP), weights=w) / 6
                        over.setdefault(par, {})[i] = w[t > CAP].sum() / w.sum()
    R = {k: np.array([v[i] for i in ii]) for k, v in R.items()}
    print("==", p, "n", len(ii), "| R learned quantiles", np.quantile(R["learned"], [0, .25, .5, .75, 1]).round(2), "| untrained", np.quantile(R["untrained"], [0, .25, .5, .75, 1]).round(2))
    print("   weight above the 44-step cap, max over gauges", {k: round(max(v.values()), 3) for k, v in over.items()}, "| learned vs untrained", spearman(R["learned"], R["untrained"], HUC[ii]),
          "| area vs R", spearman(R["learned"], AREA[ii], HUC[ii])["rho"], "| sim-head weights rank corr", stats.spearmanr(R["learned"], R["learned_sim"])[0], "capped", stats.spearmanr(R["learned"], R["learned_capped"])[0])
    area = np.log(AREA[ii])
    t = pd.DataFrame(dict(protocol=p, usgs_id=USGS[ii], huc8=HUC[ii], area_km2=AREA[ii], R_learned=R["learned"], R_untrained=R["untrained"]))
    for met in ("nse", "kge"):
        d = sc["M1"][met] - sc["M4"][met]
        for name, x in [("days 1-5", V.days15(d)[ii])] + [(f"{6 * (l + 1)} h", d[l, ii]) for l in range(4)]:
            t[f"gain_{met}_{name}"] = x
            for par in ("learned", "untrained"):
                r = R[par]
                cor.append(dict(protocol=p, metric=met, lead=name, R=par, test="gain vs R", f=(spearman, r, x, HUC[ii])))
                cor.append(dict(protocol=p, metric=met, lead=name, R=par, test="gain vs R given log area", f=(partial_spearman, r, x, area, HUC[ii])))
                cor.append(dict(protocol=p, metric=met, lead=name, R=par, test="gain vs area given R", f=(partial_spearman, area, x, r, HUC[ii])))
                if par == "learned":
                    cor.append(dict(protocol=p, metric=met, lead=name, R="-", test="gain vs area", f=(spearman, area, x, HUC[ii])))
                c = np.digitize(r, CLS[1:-1])
                for j in range(5):
                    cla.append(dict(protocol=p, metric=met, lead=name, R=par, cls=CN[j], **boot(x[c == j], HUC[ii][c == j]), improved=int((x[c == j] > 0).sum())))
    tab.append(t)
pd.concat(tab).to_csv(CSV / "a2_gauges.csv", index=False)
with get_context("fork").Pool(48) as pool:  # each bootstrap has its own seed-0 generator: same numbers as a serial run
    done = pool.starmap(run, [c["f"] for c in cor], chunksize=1)
cor = [{k: v for k, v in c.items() if k != "f"} | d for c, d in zip(cor, done)]
cor, cla = pd.DataFrame(cor), pd.DataFrame(cla)
cor.to_csv(CSV / "a2_correlations.csv", index=False)
cla.to_csv(CSV / "a2_classes.csv", index=False)
print(cor[cor.lead.isin(["days 1-5", "6 h", "24 h"]) ].round(3).to_string())
print(cla[cla.lead == "days 1-5"].round(3).to_string())
print(cla[(cla.lead != "days 1-5") & (cla.R == "learned") & (cla.metric == "nse")].round(3).to_string())

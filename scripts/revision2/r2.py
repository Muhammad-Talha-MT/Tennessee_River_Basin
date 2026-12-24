"""Shared context of the revision-2 analyses: saved scores, gauge sets, HUC-8 units, upstream-gauge structure and the two bootstraps.

Evaluation as the paper: scripts/v3_common.py (scores, days15) and scripts/revision_facts.py (HUC-8 units). Mean paired difference, 90% interval,
10,000 resamples, seed 0, over gauges and over HUC-8 subbasins.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
import pandas as pd
from scipy import stats

import revision_facts as RF
import v3_common as V
from tva_flood.hydro import paths as P
from tva_flood.hydro import splits
from tva_flood.hydro.data import Arrays, Gauges, Network

REPO = V.REPO
CSV = REPO / "reports" / "revision2"
FIG = REPO / "figures" / "revision2"
WORK = Path("/data/tva_data/models/attr/revision2")  # new inference output
D15 = V.DAYS15
NAME = {"M0": "GNN", "M1": "GNN-noIns", "M2": "GNN-noMP", "M4": "GNN-Instant", "LSTM": "LSTM", "NWM": "NWM"}

net = Network()
times = Arrays().times
G = Gauges(net, times)
assert list(G.names) == list(V.STATIONS)
CAT = RF.gauge_metadata()  # usgs_id, comid, huc8, area_km2 (NHDPlus), in station order
AREA = CAT.area_km2.to_numpy(float)
HUC = CAT.huc8.to_numpy()
USGS = CAT.usgs_id.to_numpy()
FOLD = {"gauged": np.zeros(G.count, int), "heldout": splits.gauge_folds("random", G, net), "blocked": splits.gauge_folds("blocked", G, net)}
UPM = np.stack([np.isin(G.reach, G.basins[i]) for i in range(G.count)])  # UPM[i, g]: gauge g lies in the basin of gauge i
np.fill_diagonal(UPM, False)


def withheld(p, k):
    if p == "gauged" or k == 0:
        return np.zeros(G.count, bool)
    return splits.withheld(G, net, k, {"heldout": "random", "blocked": "blocked"}[p])


def visible_up(p, i):
    return np.flatnonzero(UPM[i] & ~withheld(p, FOLD[p][i]))


def load(p):
    data = V.load_protocol(p) | {"NWM": V.load_nwm()}
    sc = {m: V.scores(*x) for m, x in data.items()}
    base = np.isfinite(sc["M0"]["nse"][3])
    assert int(base.sum()) == V.N_GAUGES[p]
    return data, sc, base


def boot(d, huc):
    """Mean with the gauge (g5, g95) and HUC-8 (h5, h95) bootstrap intervals."""
    d, huc = np.asarray(d, float), np.asarray(huc)
    ok = np.isfinite(d)
    d, huc = d[ok], huc[ok]
    if len(d) == 0:
        return dict(n=0)
    m, lo, hi = V.boot_mean(d)
    h = RF.huc_bootstrap(d, huc)
    return dict(n=len(d), n_huc=len(np.unique(huc)), mean=m, g5=lo, g95=hi, h5=h[0], h95=h[1])


def boot_stat(fn, huc, n=10_000):
    """5th and 95th percentile of ``fn(index)`` over HUC-8 resamples (all gauges of each drawn unit)."""
    u, inv = np.unique(huc, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(u))]
    rng = np.random.default_rng(0)
    draws = rng.integers(len(u), size=(n, len(u)))
    x = np.array([fn(np.concatenate([groups[k] for k in d])) for d in draws])
    return np.nanpercentile(x, [5, 95])


def spearman(x, y, huc):
    x, y, huc = map(np.asarray, (x, y, huc))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, huc = x[ok], y[ok], huc[ok]
    rho, pv = stats.spearmanr(x, y)

    def one(i):
        a, b = stats.rankdata(x[i]), stats.rankdata(y[i])
        return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
    lo, hi = boot_stat(one, huc)
    return dict(n=len(x), rho=float(rho), p=float(pv), h5=float(lo), h95=float(hi))


def partial_spearman(x, y, z, huc):
    """Spearman correlation of x and y controlling for z (Pearson partial correlation of the ranks)."""
    x, y, z = map(lambda v: np.asarray(v, float), (x, y, z))

    def one(i):
        r = np.corrcoef(np.stack([stats.rankdata(v[i]) for v in (x, y, z)]))
        return (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    rho = one(np.arange(len(x)))
    df = len(x) - 3
    t = rho * np.sqrt(df / (1 - rho**2))
    lo, hi = boot_stat(one, np.asarray(huc))
    return dict(n=len(x), rho=float(rho), p=float(2 * stats.t.sf(abs(t), df)), h5=float(lo), h95=float(hi))

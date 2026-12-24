"""B1: GEFSv12, AORC averaged to 0.25 degree cells ("coarse"), and native AORC rain after the issue. Merges the infer_b.py shards and the LSTM runs, scores every
model on the paper's masks, writes b1_gains.csv, b1_contrasts.csv, b1_medians.csv and draws figB1_gain_summary. PARTIAL=1: LSTM check and tables only for what exists."""
import os
import sys

from r2 import *

PART = int(os.environ.get("PARTIAL", 0))
RAINS = ("gefs", "coarse", "native")
GROUP = {"gauged": "gauged", "heldout": "random", "blocked": "blocked"}
SFX = {"gauged": [""], "heldout": [f"_f{k}" for k in range(1, 6)], "blocked": [f"_b{k}" for k in range(1, 4)]}
LEADS = {"days 1-5": None, "24 h": 3, "72 h": 11, "120 h": 19}


def bench(dirs, method):
    """LSTM forecasts [issue, lead, gauge] merged as V._lstm, for one method of the benchmark files."""
    out = None
    for d in dirs:
        z = np.load(d / "forecasts.npz", allow_pickle=True)
        v = z["values"][:, list(z["methods"].astype(str)).index(method)].astype(np.float32)
        if out is None:
            out = np.full((*v.shape[:2], G.count), np.nan, np.float32)
        for i, st in enumerate(z["stations"].astype(str)):
            j = np.flatnonzero(V.STATIONS == st)
            if len(j):
                out[:, :, j[0]] = np.where(np.isfinite(v[:, :, i]), v[:, :, i], out[:, :, j[0]])
    return out


def shards(v, p):
    fs = [WORK / "rain" / f"{v}_{GROUP[p]}_{k}.npz" for k in range(8)]
    if not all(f.exists() for f in fs):
        return None
    zs = [np.load(f) for f in fs]
    step = np.concatenate([z["step"] for z in zs])
    o = np.argsort(step)
    flow = np.concatenate([z["flow"] for z in zs])[o]
    return step[o], {str(r): flow[:, j] for j, r in enumerate(zs[0]["rains"])}


def collect(p):
    data, _, base = load(p)
    out = {}
    for m, (truth, gefs) in data.items():
        if m == "NWM":
            continue
        x = {"gefs": gefs}
        if m == "LSTM":
            old, new = [V.A / d for d in V.LSTM_FILES[p]], [WORK / f"lstm_coarse{s}" for s in SFX[p]]
            if not all((d / "forecasts.npz").exists() for d in new):
                continue
            x["coarse"], x["native"] = bench(new, "lstm+gefs"), bench(old, "lstm+aorc")
            again = bench(new, "lstm+aorc")
            ok = np.isfinite(again) & np.isfinite(x["native"])
            print(p, "LSTM check: native rain rerun against saved, max abs difference", np.abs(again - x["native"])[ok].max(), "same mask", bool((np.isfinite(again) == np.isfinite(x["native"])).all()))
        else:
            got = shards(m, p)
            if got is None:
                assert PART, (m, p)
                continue
            f = "forecasts_gauged.npz" if p == "gauged" else "forecasts_ungauged.npz"
            z = np.load(V.A / V.HYDRO_FILES[p][m] / f, allow_pickle=True)
            assert (z["step"].astype(int) == got[0]).all()
            x |= got[1]
            if m == "M0":
                nat = dict(gauged="eval_M0_s1_aorc", heldout="eval_M0_s1_aorc", blocked="eval_S1_M0_s1_aorc")[p]
                x["native"] = np.load(V.A / nat / f, allow_pickle=True)["values"][:, 0].astype(np.float32)
        ok = np.isfinite(gefs)
        lost = {r: int((ok & ~np.isfinite(x[r]) & np.isfinite(truth))[:, :, base].sum()) for r in RAINS}
        ok &= np.isfinite(x["coarse"]) & np.isfinite(x["native"])
        print(p, m, "scored with GEFSv12 rain", int((np.isfinite(gefs) & np.isfinite(truth))[:, :, base].sum()), "lost with each rain", lost, flush=True)
        out[m] = {r: V.scores(truth, np.where(ok, x[r], np.nan)) for r in RAINS}
    return out, base


def main():
    val = lambda s, met, li: V.days15(s[met]) if li is None else s[met][li]  # noqa: E731
    gains, cons, meds = [], [], []
    for p in ("gauged", "heldout", "blocked"):
        S, base = collect(p)
        i = np.flatnonzero(base)
        for met in ("nse", "kge"):
            for lab, li in LEADS.items():
                X = {(m, r): val(S[m][r], met, li)[i] for m in S for r in RAINS}
                for m in S:
                    for a, b, g in (("coarse", "gefs", "ii - i"), ("native", "coarse", "iii - ii"), ("native", "gefs", "iii - i")):
                        d = X[m, a] - X[m, b]
                        gains.append(dict(protocol=p, metric=met, lead=lab, model=NAME[m], gain=g, **boot(d, HUC[i]), median=np.nanmedian(d), improved=int((d > 0).sum())))
                    meds.append(dict(protocol=p, metric=met, lead=lab, model=NAME[m], **{r: np.nanmedian(X[m, r]) for r in RAINS}))
                for a, b, c in (("M0", "LSTM", "GNN - LSTM"), ("M1", "M4", "routing"), ("M0", "M2", "message passing"), ("M0", "M1", "insertion")):
                    if a not in S or b not in S:
                        continue
                    D = {r: X[a, r] - X[b, r] for r in RAINS}
                    for r in RAINS:
                        cons.append(dict(protocol=p, metric=met, lead=lab, contrast=c, gauges="all", rain=r, **boot(D[r], HUC[i]), improved=int((D[r] > 0).sum())))
                    cons.append(dict(protocol=p, metric=met, lead=lab, contrast=c, gauges="all", rain="native - gefs", **boot(D["native"] - D["gefs"], HUC[i])))
                    if c == "insertion" and p != "blocked":
                        nest = np.array([len(visible_up(p, g)) > 0 if p == "gauged" else UPM[g].any() for g in i])
                        assert nest.sum() == {"gauged": 44, "heldout": 40}[p], nest.sum()
                        for r in RAINS:
                            cons.append(dict(protocol=p, metric=met, lead=lab, contrast=c, gauges="nested", rain=r, **boot(D[r][nest], HUC[i][nest]), improved=int((D[r][nest] > 0).sum())))
    if PART:
        return print(pd.DataFrame(gains).query("metric=='nse'").round(3).to_string())
    for n, t in (("gains", gains), ("contrasts", cons), ("medians", meds)):
        pd.DataFrame(t).to_csv(CSV / f"b1_{n}.csv", index=False)
        print(pd.DataFrame(t).query("metric=='nse'" if n != "medians" else "lead=='days 1-5'").round(3).to_string())


main()

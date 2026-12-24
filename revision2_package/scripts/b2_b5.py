"""B2 (KGE components), B3 (each blocked basin), B4 (cluster sign-flip tests), B5 (simple baselines), and the two influential routing gauges. Saved forecasts only."""
import itertools
import sys

from r2 import *

CON = pd.read_csv(REPO / "reports/section5/s5_3_contrasts.csv")
KEY = {"Gauged": "gauged", "Random hold-out": "heldout", "Blocked basins": "blocked"}
CON = CON[CON.n > 0].assign(p=lambda d: d.protocol.map(KEY))
assert len(CON) == 22
L = {p: load(p) for p in V.PROTOCOLS}
nm = lambda c: " - ".join(NAME[x] for x in c.split(" - "))  # noqa: E731


def pair(p, c, met):
    _, sc, base = L[p]
    a, b = c.split(" - ")
    i = np.flatnonzero(base & np.isfinite(sc[a]["nse"][3]) & np.isfinite(sc[b]["nse"][3]))
    return i, (V.days15(sc[a][met]) - V.days15(sc[b][met]))[i]


def b2():
    rows = []
    for p in ("heldout", "blocked"):
        _, sc, base = L[p]
        i = np.flatnonzero(base)
        for c in ("M1 - M4", "M0 - M2"):
            a, b = (sc[m] for m in c.split(" - "))
            for lab, f in (("r", lambda s: s["r"]), ("|1 - alpha|", lambda s: np.abs(1 - s["alpha"])), ("|1 - beta|", lambda s: np.abs(1 - s["beta"])), ("KGE", lambda s: s["kge"])):
                d = (V.days15(f(a)) - V.days15(f(b)))[i]
                good = d > 0 if lab in ("r", "KGE") else d < 0
                rows.append(dict(protocol=p, contrast=nm(c), quantity=lab, first=V.days15(f(a))[i].mean(), second=V.days15(f(b))[i].mean(), **boot(d, HUC[i]), improved=int(good.sum())))
            kge = lambda q: 1 - np.sqrt(sum((q[k] - 1) ** 2 for k in q))  # noqa: E731
            share = {k: 0 for k in ("r", "alpha", "beta")}  # exact split of the KGE change (mean over the six orders of replacing one component after the other)
            for order in itertools.permutations(share):
                cur = {k: b[k] for k in share}
                for k in order:
                    new = dict(cur, **{k: a[k]})
                    share[k] = share[k] + (kge(new) - kge(cur)) / 6
                    cur = new
            tot = sum(V.days15(share[k])[i] for k in share)
            assert np.allclose(tot, (V.days15(a["kge"]) - V.days15(b["kge"]))[i])
            for k in share:
                d = V.days15(share[k])[i]
                rows.append(dict(protocol=p, contrast=nm(c), quantity=f"KGE change from {k}", **boot(d, HUC[i]), improved=int((d > 0).sum())))
    T = pd.DataFrame(rows)
    T.to_csv(CSV / "b2_kge_components.csv", index=False)
    print(T.round(3).to_string())


def b3():
    _, sc, base = L["blocked"]
    f = FOLD["blocked"]
    rows, per = [], []
    for k in (1, 2, 3):
        for c in CON[CON.p == "blocked"].contrast:
            r = dict(block=f"B{k}", contrast=nm(c))
            for met in ("nse", "kge"):
                i, d = pair("blocked", c, met)
                x = d[f[i] == k]
                r |= {"n": len(x), f"mean_{met}": x.mean(), f"median_{met}": np.median(x), f"improved_{met}": int((x > 0).sum())}
            rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(CSV / "b3_blocks.csv", index=False)
    print(T.round(3).to_string())
    for i in sorted(np.flatnonzero(base), key=lambda i: (f[i], AREA[i])):
        per.append(dict(block=f"B{f[i]}", usgs_id=USGS[i], area_km2=AREA[i], **{f"{met}_{NAME[m]}": V.days15(sc[m][met])[i] for met in ("nse", "kge") for m in ("M0", "M1", "M2", "M4", "LSTM", "NWM")}))
    G_ = pd.DataFrame(per)
    G_.to_csv(CSV / "b3_gauges.csv", index=False)
    print(G_.round(3).to_string())


def signflip(d, huc, n=10_000):
    u, inv = np.unique(huc, return_inverse=True)
    s = np.bincount(inv, weights=d)
    if len(u) <= 13:
        sg = np.array(list(itertools.product((1, -1), repeat=len(u))))
        t = np.abs(sg @ s)
        return float((t >= abs(s.sum()) - 1e-12).mean()), len(u)
    sg = np.random.default_rng(0).choice((-1, 1), size=(n, len(u)))
    return float((1 + (np.abs(sg @ s) >= abs(s.sum()) - 1e-12).sum()) / (n + 1)), len(u)


def b4():
    rows = []
    for r in CON.itertuples():
        out = dict(p=r.p, contrast=nm(r.contrast), n=int(r.n))
        for met in ("nse", "kge"):
            i, d = pair(r.p, r.contrast, met)
            b = boot(d, HUC[i])
            q, u = signflip(d, HUC[i])
            out |= {f"mean_{met}": b["mean"], f"g5_{met}": b["g5"], f"g95_{met}": b["g95"], f"h5_{met}": b["h5"], f"h95_{met}": b["h95"], "clusters": u, f"flip_{met}": q, f"wilcoxon_{met}": V.wilcoxon_p(d)}
        out |= dict(eq1=r.equivalent_0p01, eq2=r.equivalent_0p02)
        rows.append(out)
    T = pd.DataFrame(rows)
    for met in ("nse", "kge"):
        for t in ("flip", "wilcoxon"):
            T[f"{t}_holm_{met}"] = T.groupby("p")[f"{t}_{met}"].transform(lambda x: V.holm(list(x)))
    ref = CON.set_index(["p", "contrast"]).wilcoxon_p_holm.to_numpy()
    assert np.allclose(T.wilcoxon_holm_nse, ref)
    ex = (T.g5_nse > 0) | (T.g95_nse < 0)
    eq = np.where(T.eq1, "Equivalent 0.01", np.where(T.eq2, "Equivalent 0.02", ""))
    st = lambda h: np.where(eq != "", eq, np.where((h < 0.05) & ex, "Different", "Inconclusive"))  # noqa: E731
    T["status_now"], T["status_flip"] = st(T.wilcoxon_holm_nse), st(T.flip_holm_nse)
    T["changes"] = T.status_now != T.status_flip
    T.to_csv(CSV / "b4_signflip.csv", index=False)
    print(T[["p", "contrast", "clusters", "mean_nse", "wilcoxon_holm_nse", "flip_nse", "flip_holm_nse", "status_now", "status_flip", "changes", "mean_kge", "wilcoxon_holm_kge", "flip_kge", "flip_holm_kge"]].round(4).to_string())


def b5():
    leads = [6, 12, 18, 24, 48, 72, 120]
    li = [h // 6 - 1 for h in leads]
    z = np.load(V.A / "eval_M0_s1/forecasts_gauged.npz", allow_pickle=True)
    names = list(z["methods"].astype(str))
    per = z["values"][:, names.index("persistence")]
    data, sc, base = L["gauged"]
    s = V.scores(data["M0"][0], per)["nse"]
    row = lambda lab, x, i: dict(model=lab, n=len(i), **{f"{h} h": float(np.nanmedian(x[l][i])) for h, l in zip(leads, li)}, **{"days 1-5": V.days15_of_median(x, i)})  # noqa: E731
    i = np.flatnonzero(base)
    A_ = [row("Persistence", s, i)] + [row(NAME[m], sc[m]["nse"], i) for m in ("M0", "M1", "LSTM", "NWM")]
    # nested withheld gauges: nearest visible upstream gauge, area-scaled and lagged
    data, sc, base = L["heldout"]
    q = [np.load(WORK / f"insertion_{r}.npz") for r in range(4)]
    o = np.argsort(np.concatenate([d["step"] for d in q]))
    step = np.concatenate([d["step"] for d in q])[o]
    tau = np.concatenate([d["tau_h"] for d in q])[o]
    seen = np.concatenate([d["seen"] for d in q])[o]
    to_g, from_g = q[0]["to_g"], q[0]["from_g"]
    obs = pd.DataFrame(G.observed)
    last = obs.ffill(limit=P.INNOVATION - 1).to_numpy()  # last value within 8 days
    truth = data["M0"][0]
    fc = np.full(truth.shape, np.nan, np.float32)
    for i in np.flatnonzero(base):
        v = visible_up("heldout", i)
        if len(v) == 0:
            continue
        k = FOLD["heldout"][i] - 1
        ps = np.flatnonzero((to_g == i) & np.isin(from_g, v))
        x = np.where(seen[:, k][:, from_g[ps]], tau[:, k][:, ps], np.inf)
        mean_tau = np.array([x[np.isfinite(x[:, j]), j].mean() if np.isfinite(x[:, j]).any() else np.inf for j in range(len(ps))])
        for t, st_ in enumerate(step):
            ok = np.isfinite(x[t])
            if not ok.any():
                continue
            j = np.flatnonzero(ok)[np.argmin(x[t][ok])]
            g, lag = from_g[ps[j]], int(np.round(mean_tau[j] / 6))
            src = np.minimum(st_ + np.arange(40) - lag, st_ - 1)  # never after the last observed interval
            fc[t, :, i] = last[src, g] * AREA[i] / AREA[g]
    s = V.scores(truth, np.where(np.isfinite(truth), fc, np.nan))["nse"]
    i = np.flatnonzero(np.isfinite(s[3]) & base)
    cover = np.isfinite(fc[:, 3][:, i]) & np.isfinite(truth[:, 3][:, i])
    print("nested gauges with the baseline", len(i), "share of scored issues covered: min", (cover.sum(0) / np.isfinite(truth[:, 3][:, i]).sum(0)).min())
    B_ = [row("Nearest upstream gauge, scaled and lagged", s, i)] + [row(NAME[m], sc[m]["nse"], i) for m in ("M0", "M1", "LSTM", "NWM")]
    T = pd.concat([pd.DataFrame(A_).assign(protocol="gauged"), pd.DataFrame(B_).assign(protocol="heldout nested")])
    T.to_csv(CSV / "b5_baselines.csv", index=False)
    print(T.round(3).to_string())
    for h, l in zip(leads, li):
        d = sc["M0"]["nse"][l][i] - s[l][i]
        print(h, "GNN better than the upstream baseline at", int((d > 0).sum()), "of", len(i), end="; ")
    print()


def two():
    data, sc, base = L["heldout"]
    i = np.flatnonzero(base)
    t = pd.read_csv(CSV / "a2_gauges.csv", dtype={"usgs_id": str}).query("protocol == 'heldout'").set_index("usgs_id").reindex(USGS[i])
    big = np.isin(USGS[i], ["0351706800", "03597860"])
    rows = []
    med = lambda d, h: dict(median=np.median(d), **dict(zip(("mg5", "mg95"), np.percentile(np.median(d[np.random.default_rng(0).integers(0, len(d), (10_000, len(d)))], 1), [5, 95]))), **dict(zip(("mh5", "mh95"), boot_stat(lambda x: np.median(d[x]), h))))  # noqa: E731
    for met in ("nse", "kge"):
        d = (V.days15(sc["M1"][met]) - V.days15(sc["M4"][met]))[i]
        for lab, m in (("all", np.ones(len(i), bool)), ("without the two", ~big)):
            rows.append(dict(metric=met, sample=lab, **boot(d[m], HUC[i][m]), **med(d[m], HUC[i][m]), improved=int((d[m] > 0).sum()), wilcoxon=V.wilcoxon_p(d[m])))
    T = pd.DataFrame(rows)
    T.to_csv(CSV / "routing_two_gauges.csv", index=False)
    print(T.round(4).to_string())
    truth = data["M0"][0]
    rank = lambda x, v: f"{(x < v).mean():.2f}"  # noqa: E731
    sd = np.nanstd(truth[:, 3], 0)[i]
    mean = np.nanmean(truth[:, 3], 0)[i]
    trsd = np.asarray(G.std_raw)[i]
    trm = np.asarray(G.mean_raw)[i]
    for j in np.flatnonzero(big):
        g = i[j]
        print("\n", USGS[g], "area", AREA[g], "HUC", HUC[g], "fold", FOLD["heldout"][g], "R", t.R_learned.iloc[j], t.R_untrained.iloc[j], "| test issues scored", int(np.isfinite(truth[:, 3, g]).sum()))
        print("  observed mean", mean[j], "sd", sd[j], "cv", sd[j] / mean[j], "rank of cv", rank(sd / mean, sd[j] / mean[j]), "| specific sd mm/6h rank", rank(sd / AREA[i], sd[j] / AREA[g]), "| training mean, sd", trm[j], trsd[j])
        for m in ("M0", "M1", "M2", "M4", "LSTM", "NWM"):
            print("  ", NAME[m], {k: round(float(V.days15(sc[m][k])[g]), 3) for k in ("nse", "kge", "r", "alpha", "beta")}, "leads", np.round(sc[m]["nse"][[0, 3, 7, 11, 19], g], 2))
        # how concentrated is the squared-error difference in time (24 h lead)
        e = (data["M4"][1][:, 3, g] - truth[:, 3, g]) ** 2 - (data["M1"][1][:, 3, g] - truth[:, 3, g]) ** 2
        ok = np.isfinite(e)
        o = np.argsort(-e[ok])
        ti = times[np.load(V.A / "eval_M0_s1/forecasts_gauged.npz")["step"][ok]]
        print("   share of the 24 h squared-error reduction in the top 1, 5, 20 issues", [round(float(e[ok][o[:k]].sum() / e[ok].sum()), 2) for k in (1, 5, 20)], "top issues", [str(ti[x].date()) for x in o[:5]])
        print("   top issue: obs, Instant, noIns", truth[ok][o[:5], 3, g].round(1), data["M4"][1][ok][o[:5], 3, g].round(1), data["M1"][1][ok][o[:5], 3, g].round(1))
        print("   upstream catalog gauges", USGS[UPM[g]], "visible", USGS[visible_up("heldout", g)], "| downstream", USGS[UPM[:, g]])


for name in sys.argv[1:]:
    globals()[name]()

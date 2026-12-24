"""Check of the 0.25 degree AORC rain: against native AORC at reaches and basin means (60 issues), missing masks, and correlation of each rain with GEFSv12 cells."""
from r2 import *
from tva_flood.data.rain_forecasts import RainForecasts
a = Arrays()
C, F = RainForecasts(WORK / "aorc_quarter_degree"), RainForecasts(P.GEFS_OPERATIONAL)
steps = np.load(V.A / "eval_M0_s1/forecasts_ungauged.npz")["step"][::32]
mean, std = float(a.mean[0]), float(a.std[0])
from tva_flood.hydro.samples import PRECIP
mean, std = float(a.mean[PRECIP]), float(a.std[PRECIP])
N, K, E, bad = [], [], [], 0
for s in steps:
    w, v = a.read("weather", s, s + 40)[:, :, PRECIP], a.read("weather_valid", s, s + 40)[:, :, PRECIP].astype(bool)
    n = np.where(v, np.expm1(w.astype(np.float64) * std + mean), np.nan)
    c, g = C.get(times[s].normalize()), F.get(times[s].normalize())
    bad += int((v & ~np.isfinite(c)).sum())
    bas = lambda x: np.stack([np.nansum(np.where(np.isfinite(x[:, b]), x[:, b], 0) * net.area[b], 1) / net.area[b].sum() for b in G.basins], 1)
    N.append(bas(n)); K.append(bas(c)); E.append(bas(np.where(v, g, np.nan)))
    if s == steps[5]:
        ok = v & np.isfinite(c)
        print("reach totals over 10 days: native", n[:, v.all(0)].sum(0).mean(), "coarse", c[:, v.all(0)].sum(0).mean(), "reach corr", np.corrcoef(n[ok], c[ok])[0, 1])
N, K, E = map(np.stack, (N, K, E))
print("issues", len(steps), "reach-steps valid in native but missing in coarse", bad)
print("basin-mean six-hour rain, mean mm: native", N.mean(), "coarse", K.mean(), "GEFSv12", E.mean())
print("median gauge corr native-coarse", np.median([np.corrcoef(N[..., i].ravel(), K[..., i].ravel())[0, 1] for i in range(G.count)]), "min", min(np.corrcoef(N[..., i].ravel(), K[..., i].ravel())[0, 1] for i in range(G.count)),
      "| native-GEFSv12", np.median([np.corrcoef(N[..., i].ravel(), E[..., i].ravel())[0, 1] for i in range(G.count)]))

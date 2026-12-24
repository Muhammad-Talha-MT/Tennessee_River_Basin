"""B1 inference with trained checkpoints, no training: all GNN variants with observed AORC rain after the issue, averaged to 0.25 degree cells ("coarse") or at
native resolution ("native"). Jobs = (variant, protocol group, issue shard); one process per GPU takes the next free job (a claim file). Output
WORK/rain/{variant}_{group}_{shard}.npz: step, rains, flow [issue, rain, lead, gauge], unmasked.
CHECK=1: 6 issues with GEFSv12 and native rain, compared with the saved forecasts.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("WORLD", "1")
from infer_a import A, DEV, FUTURE, OUT, P, load_model, prefetch, setup, splits
from tva_flood.data.rain_forecasts import RainForecasts

RAIN = OUT / "rain"
SHARDS = 8
CHECK = int(os.environ.get("CHECK", 0))


def jobs():
    out = []
    for shard in range(SHARDS):
        for v in ("M4", "M1", "M2", "M0"):
            for group in ("random", "blocked", "gauged"):
                if v == "M4" and group == "gauged":
                    continue
                out.append((v, group, shard))
    return out


def models_of(v, group, s):
    if group == "gauged":
        return {0: load_model(A / f"{v}_s1/best.pt", s, DEV)[0]}
    names = {k: f"{v}_s1_f{k}" for k in range(1, 6)} if group == "random" else {k: f"S1_{v}_s1_b{k}" for k in range(1, 4)}
    return {k: load_model(A / n / "best.pt", s, DEV)[0] for k, n in names.items()}


def run(v, group, steps, rains, s, gpu, coarse):
    G = s.gauges.count
    models = models_of(v, group, s)
    scheme = "random" if group == "random" else "blocked"
    fold = splits.gauge_folds(scheme, s.gauges, s.network)
    held = {k: np.zeros(G, bool) if k == 0 else splits.withheld(s.gauges, s.network, k, scheme) for k in models}
    flow = np.full((len(steps), len(rains), P.HORIZON, G), np.nan, np.float32)
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for n, (step, sample) in enumerate(prefetch(s, steps)):
            base = gpu.batch(sample)
            day = s.arrays.times[step].normalize()
            for k, m in models.items():
                view = gpu.with_gauges(base, s.gauge_view(step, s.eligible(step, held[k]), held[k]))
                use = np.ones(G, bool) if k == 0 else fold == k
                for j, r in enumerate(rains):
                    b = view if r == "native" else gpu.with_rain(view, coarse.get(day) if r == "coarse" else s.rain.get("gefs", day))
                    f = m(b)["gauge"][:, FUTURE].T.float().cpu().numpy()
                    flow[n, j][:, use] = f[:, use]
                    if getattr(m, "router", None) is not None:
                        m.router.ops = None
    del models
    torch.cuda.empty_cache()
    return flow


def check(s, gpu, issues, coarse):
    steps = [int(x) for x in issues[:: len(issues) // 6][:6]]
    for v, group, native in (("M0", "random", "eval_M0_s1_aorc"), ("M0", "gauged", "eval_M0_s1_aorc"), ("M1", "random", None), ("M2", "blocked", None), ("M4", "random", None), ("M4", "blocked", None)):
        t = time.time()
        f = run(v, group, steps, ("gefs", "native"), s, gpu, coarse)
        t = (time.time() - t) / 12
        for j, name in enumerate((("eval_S1_" if group == "blocked" else "eval_") + f"{v}_s1", native)):
            if name is None:
                continue
            z = np.load(A / name / ("forecasts_gauged.npz" if group == "gauged" else "forecasts_ungauged.npz"), allow_pickle=True)
            pos = np.searchsorted(z["step"], steps)
            ref = z["values"][pos, 0]
            ok = np.isfinite(ref)
            d = np.abs(f[:, j] - ref)[ok]
            print(v, group, name, "n", ok.sum(), "max abs", d.max(), "median rel", np.median(d / np.maximum(np.abs(ref[ok]), 1e-3)), f"{t:.2f} s per issue and rain", flush=True)


def main():
    s, gpu, issues = setup()
    coarse = RainForecasts(OUT / "aorc_quarter_degree")
    if CHECK:
        return check(s, gpu, issues, coarse)
    RAIN.mkdir(parents=True, exist_ok=True)
    for v, group, shard in jobs():
        name = f"{v}_{group}_{shard}"
        claim = RAIN / f"{name}.claim"
        if (RAIN / f"{name}.npz").exists():
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        rains = ("coarse",) if v == "M0" else ("coarse", "native")
        steps = [int(x) for x in issues[shard::SHARDS]]
        t = time.time()
        flow = run(v, group, steps, rains, s, gpu, coarse)
        np.savez(RAIN / f"{name}.part.npz", step=np.array(steps), rains=np.array(rains), flow=flow)
        (RAIN / f"{name}.part.npz").rename(RAIN / f"{name}.npz")
        claim.unlink()
        print(name, f"{(time.time() - t) / 60:.1f} min", flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()

"""Part A inference with trained checkpoints, no training (one process per GPU: RANK, WORLD, CUDA_VISIBLE_DEVICES).

insertion : the five random-fold GNN (M0) models at every test issue. The trunk, routing and gauge head run once; the corrections at visible gauges
            are then routed to the gauges with several operators (forecast at lead l = max(0, routed + routed corrections)):
              off         no insertion (same weights)
              current     Equation 8 (every visible gauge, correction against the routed flow before insertion, full weight)
              incremental (a) from upstream to downstream, correction at B against the routed flow at B plus the corrections already routed to B
              nearest     (b) only visible gauges with no other visible gauge between them and the target
              observed    (c) current, corrections set to zero after the issue
            Also the travel time (h) the router applies from every gauge to every gauge below it, and which gauges were visible, at each issue.
travel    : GNN-noIns (M1) fold and blocked models at every 10th test issue: mean travel time of every reach -> gauge pair with the learned and with the
            untrained channel parameters (n = 0.04, depth 0.27, lake 1.0 m/s; same reference flow), and mean lateral inflow per reach.
"""
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tva_flood.evaluation.benchmark import load_nwm
from tva_flood.hydro import paths as P
from tva_flood.hydro import splits
from tva_flood.hydro.channel import ManningRouter
from tva_flood.hydro.evaluate import FUTURE, NWMReaches, load_model, test_issues
from tva_flood.hydro.samples import Device, Samples

A = P.MODELS / "attr"
OUT = A / "revision2"
RANK, WORLD = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD", 1))
LIMIT = int(os.environ.get("LIMIT", 0))
DEV = torch.device("cuda:0")
OPS = ("off", "current", "incremental", "nearest", "observed")


def setup():
    s = Samples()
    gpu = Device(s.network, s.gauges, s.arrays, DEV)
    nwm, _ = load_nwm(P.NWM_GAUGES)
    issues, _ = test_issues(s, nwm, NWMReaches().days())
    assert len(issues) == 1917
    return s, gpu, issues


def prefetch(s, steps, workers=3):
    """Samples of ``steps`` in order, built ahead in threads."""
    with ThreadPoolExecutor(workers) as pool:
        waiting = deque()
        for step in steps:
            waiting.append((step, pool.submit(s.build, step, "aorc")))
            if len(waiting) > workers:
                step_, job = waiting.popleft()
                yield step_, job.result()
        while waiting:
            step_, job = waiting.popleft()
            yield step_, job.result()


def batch(s, gpu, base, step, held, rain):
    view = gpu.with_gauges(base, s.gauge_view(step, s.eligible(step, held), held))
    return gpu.with_rain(view, rain)


def insertion():
    s, gpu, issues = setup()
    G = s.gauges.count
    fold = splits.gauge_folds("random", s.gauges, s.network)
    held = {k: splits.withheld(s.gauges, s.network, k, "random") for k in range(1, 6)}
    models = {k: load_model(A / f"M0_s1_f{k}/best.pt", s, DEV)[0] for k in held}
    up = np.stack([np.isin(s.gauges.reach, b) for b in s.gauges.basins])  # up[i, g]: g in the basin of i
    np.fill_diagonal(up, False)
    up = torch.as_tensor(up, device=DEV)
    grab = {}
    for m in models.values():
        r = m.router
        on = r.insert_to_gauge >= 0
        m.to_g, m.from_g = r.insert_to_gauge[on].long(), r.insert_from[on].long()
        m.pair_at = r.insert_pairs[on]
        original = m.insertion

        def hook(b, routed_full, forecast, shown, original=original):
            grab.update(b=b, routed=routed_full, forecast=forecast, shown=shown)
            return original(b, routed_full, forecast, shown)
        m.insertion = hook
    mine = issues[RANK::WORLD]
    mine = mine[:LIMIT] if LIMIT else mine
    flows = np.full((len(mine), len(OPS), P.HORIZON, G), np.nan, np.float32)
    m1 = models[1]
    tau = np.full((len(mine), 5, len(m1.to_g)), np.nan, np.float32)
    seen = np.zeros((len(mine), 5, G), bool)
    lead = slice(P.PAST, P.FLOW_STEPS)
    began = time.time()
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for n, (step, sample) in enumerate(prefetch(s, mine)):
            base = gpu.batch(sample)
            rain = s.rain.get("gefs", s.arrays.times[step].normalize())
            for k, m in models.items():
                grab.clear()
                b = batch(s, gpu, base, step, held[k], rain)
                out = m(b)
                assert grab  # some gauge is visible at every issue
                routed, forecast, shown = grab["routed"], grab["forecast"], grab["shown"]
                observed = b["observed"][P.HISTORY - P.PAST : P.WINDOW].T
                past = torch.arange(P.FLOW_STEPS, device=DEV) < P.PAST
                known = torch.where(past[None], torch.isfinite(observed), torch.ones_like(observed, dtype=bool)) & shown[:, None]
                target = torch.where(past[None], torch.nan_to_num(observed), torch.zeros_like(routed))
                target[:, lead] = forecast[:, P.INNOVATION :].float()
                raw = torch.where(known, target - routed, torch.zeros_like(routed))
                R = m.router
                route = lambda d, op="insert_gauges": R(d, op=op)  # noqa: E731
                add = dict(off=torch.zeros_like(routed), current=route(raw))
                d = raw
                for depth in range(20):  # exact after as many passes as gauges on the longest visible path
                    new = torch.where(known, raw - route(d), torch.zeros_like(raw))
                    done = torch.equal(new, d)
                    d = new
                    if done:
                        break
                add["incremental"] = route(d)
                v = shown.float()
                between = (up.float() * v[None]) @ up.float() > 0  # [i, g]: a visible h with h in basin(i) and g in basin(h)
                keep = (~between)[m.to_g, m.from_g].float()
                values, pattern = R.ops["insert_gauges"]
                R.ops["nearest"] = (values * keep.repeat(2), pattern)
                add["nearest"] = route(raw, "nearest")
                add["observed"] = route(torch.where(past[None], raw, torch.zeros_like(raw)))
                mine_g = fold == k
                for j, name in enumerate(OPS):
                    f = (routed + add[name])[:, lead].clamp_min(0).T.float().cpu().numpy()
                    flows[n, j][:, mine_g] = f[:, mine_g]
                same = out["gauge"][:, FUTURE].T.float().cpu().numpy()
                assert np.abs(same - flows[n, 1])[:, mine_g].max() <= 0.02 * max(1.0, np.abs(same[:, mine_g]).max()), "current operator differs"
                tau[n, k - 1] = (R.last_tau[m.pair_at] * 6).cpu().numpy()
                seen[n, k - 1] = shown.cpu().numpy()
                R.ops = None
            if RANK == 0 and n % 20 == 0:
                print(f"{n + 1}/{len(mine)} {(time.time() - began) / 60:.1f} min, passes {depth + 1}", flush=True)
    np.savez_compressed(OUT / f"insertion_{RANK}.npz", step=np.array(mine), ops=np.array(OPS), flow=flows, tau_h=tau, seen=seen,
                        to_g=m1.to_g.cpu().numpy(), from_g=m1.from_g.cpu().numpy())


def travel():
    s, gpu, issues = setup()
    use = issues[::10]
    use = use[:LIMIT] if LIMIT else use
    jobs = [("random", k, f"M1_s1_f{k}") for k in range(1, 6)] + [("blocked", k, f"S1_M1_s1_b{k}") for k in range(1, 4)]
    fresh = ManningRouter().to(DEV)
    fresh.attach(s.network, s.gauges.reach, DEV)
    pairs = fresh.gauge_pairs
    for scheme, k, name in jobs[RANK::WORLD]:
        m = load_model(A / name / "best.pt", s, DEV)[0]
        held = splits.withheld(s.gauges, s.network, k, scheme)
        acc = {key: torch.zeros(len(pairs), dtype=torch.float64, device=DEV) for key in ("learned", "untrained")}
        flow = {key: torch.zeros(s.network.n, dtype=torch.float64, device=DEV) for key in ("sim", "observed")}
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            for step, sample in prefetch(s, use):
                b = batch(s, gpu, gpu.batch(sample), step, held, s.rain.get("gefs", s.arrays.times[step].normalize()))
                h = m.trunk(b["steps"], b["reach"], m.graph)
                inflow = (0.5 * torch.nn.functional.softplus(m.simulation(h).float()[..., 0])) * b["area"][:, None] / 21.6
                q = inflow * torch.exp(2 * torch.tanh(m.observed(h).float()[..., 0]))
                ref = m.router.reference_flow(inflow)
                with torch.autocast("cuda", enabled=False):
                    for key, r in (("learned", m.router), ("untrained", fresh)):
                        acc[key] += r.pair_time(r.reach_time(ref))[pairs].double() * 6
                flow["sim"] += inflow.mean(1).double()
                flow["observed"] += q.mean(1).double()
        np.savez_compressed(OUT / f"travel_{name}.npz", steps=np.array(use), pair_gauge=fresh.gauge_pos.cpu().numpy(),
                            pair_reach=fresh.pair_col[pairs].cpu().numpy(), pair_share=fresh.pair_share[pairs].cpu().numpy(),
                            **{f"tau_{key}_h": (v / len(use)).cpu().numpy() for key, v in acc.items()},
                            **{f"inflow_{key}": (v / len(use)).cpu().numpy() for key, v in flow.items()})
        print(name, "done", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"insertion": insertion, "travel": travel}[sys.argv[1]]()
    print("COMPLETE", flush=True)

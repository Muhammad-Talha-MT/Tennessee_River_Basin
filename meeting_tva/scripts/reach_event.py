"""TVA meeting: one forecast at every reach for a flood event (single GPU, a few minutes). For each issue, the paper's GNN (M0, all-gauge model,
every gauge's recent flow visible, GEFS rain) is run over the whole network (full=True); saved with the NWM medium-range forecast and the NWM v3.0
retrospective (the reach-level reference) at all 58,834 reaches, leads 6-240 h. Writes /data/tva_data/models/tva_meeting/reach_event.npz.
Run: CUDA_VISIBLE_DEVICES=0 python meeting_tva/scripts/reach_event.py --issues 2021-03-26 2021-03-27
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import numpy as np
import pandas as pd
import torch

from tva_flood.hydro import paths as P
from tva_flood.hydro.evaluate import FUTURE, NWMReaches, load_model
from tva_flood.hydro.samples import Device, Samples

p = argparse.ArgumentParser()
p.add_argument("--issues", nargs="+", required=True)
p.add_argument("--model", default=str(P.MODELS / "attr/M0_s1/best.pt"))
a = p.parse_args()
device = torch.device("cuda:0")
s = Samples()
times = s.arrays.times
gpu = Device(s.network, s.gauges, s.arrays, device)
model = load_model(Path(a.model), s, device)[0]
nwm = NWMReaches()
none = np.zeros(s.gauges.count, bool)
out = dict(gnn=[], retro=[], nwm=[], issue=[])
with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
    for t in a.issues:
        step = int(times.get_loc(pd.Timestamp(t)))
        day = times[step].normalize()
        base = gpu.batch(s.build(step, "aorc"))
        view = gpu.with_gauges(base, s.gauge_view(step, s.eligible(step, none), none))
        res = model(gpu.with_rain(view, s.rain.get("gefs", day)), full=True)
        out["gnn"].append(res["reach"][:, FUTURE].T.float().cpu().numpy())
        out["retro"].append(s.arrays.flow_raw(base["nwm"][FUTURE].cpu().numpy()).astype(np.float32))
        out["nwm"].append(np.asarray(nwm.get(day), dtype=np.float32))
        out["issue"].append(str(times[step]))
        print("done", t, out["gnn"][-1].shape, flush=True)
np.savez_compressed(P.ROOT / "models/tva_meeting/reach_event.npz", comid=s.network.ids, area=s.network.area,
                    **{k: np.stack(v) if k != "issue" else np.array(v) for k, v in out.items()})
print("saved")

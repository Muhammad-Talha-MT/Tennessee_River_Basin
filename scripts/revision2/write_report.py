"""Assemble reports/revision2_facts.md: the Part A text (scratch copy, argument 1) with the additions of 2026-12-24; every table is generated from the CSVs in reports/revision2."""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
C = REPO / "reports/revision2"
src = Path(sys.argv[1]).read_text()
T = REPO / "scripts/revision2/report_text.md"
f3 = lambda x: f"{x:+.3f}"  # noqa: E731
iv = lambda a, b: f"[{a:+.3f}, {b:+.3f}]"  # noqa: E731
PN = {"gauged": "Gauged", "heldout": "Random", "blocked": "Blocked"}
ND = " - "


def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def t_operators():
    d = pd.read_csv(C / "a1_4_operators.csv")
    d = d[(d.group == "nested 40") & (d.reference == "GNN-noIns")]
    a, b = (d[d.operator == o].set_index("lead_h") for o in ("current", "incremental"))
    return md(["Lead", "Current: mean", "Gauge", "HUC-8", "Incremental: mean", "Gauge", "HUC-8"],
              [[k if k.startswith("days") else k + " h"] + [z for q in (a, b) for z in (f3(q["mean"][k]), iv(q.g5[k], q.g95[k]), iv(q.h5[k], q.h95[k]))]
               for k in ["6", "12", "18", "24", "30", "36", "42", "48", "60", "72", "96", "120", "168", "240", "days 1-5"]])


def t_two():
    d = pd.read_csv(C / "routing_two_gauges.csv")
    return md(["Score", "Gauges", "n", "Mean", "Gauge", "HUC-8", "Median", "Gauge", "HUC-8", "Improved"],
              [[r.metric.upper(), r["sample"], r.n, f3(r["mean"]), iv(r.g5, r.g95), iv(r.h5, r.h95), f3(r["median"]), iv(r.mg5, r.mg95), iv(r.mh5, r.mh95), r.improved] for _, r in d.iterrows()])


def t_b2():
    d = pd.read_csv(C / "b2_kge_components.csv")
    return md(["Protocol", "Contrast", "Quantity", "Mean change", "Gauge", "HUC-8", "Gauges improved"],
              [[PN[r.protocol], r.contrast, r.quantity, f3(r["mean"]), iv(r.g5, r.g95), iv(r.h5, r.h95), f"{r.improved} of {r.n}"] for _, r in d.iterrows()])


def t_b3():
    d = pd.read_csv(C / "b3_blocks.csv")
    out = []
    for c in d.contrast.unique():
        q = d[d.contrast == c].set_index("block")
        out.append([c] + [f"{f3(q[f'mean_{m}'][b])} ({q[f'improved_{m}'][b]}/{q.n[b]})" for m in ("nse", "kge") for b in ("B1", "B2", "B3")])
    return md(["Contrast", "NSE B1", "NSE B2", "NSE B3", "KGE B1", "KGE B2", "KGE B3"], out)


def t_b3g(met):
    d = pd.read_csv(C / "b3_gauges.csv", dtype={"usgs_id": str})
    ms = ["GNN", "GNN-noIns", "GNN-noMP", "GNN-Instant", "LSTM", "NWM"]
    return md(["Basin", "USGS", "km2"] + ms, [[r.block, r.usgs_id, f"{r.area_km2:,.0f}"] + [f"{r[f'{met}_{m}']:.3f}" for m in ms] for _, r in d.iterrows()])


def t_b4():
    d = pd.read_csv(C / "b4_signflip.csv")
    p = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"  # noqa: E731
    return md(["Protocol", "Contrast", "Clusters", "NSE mean", "flip p", "flip Holm", "Holm now", "Status now", "Status with flip test", "KGE mean", "flip p", "flip Holm", "Holm now"],
              [[PN[r.p], r.contrast, r.clusters, f3(r.mean_nse), p(r.flip_nse), p(r.flip_holm_nse), p(r.wilcoxon_holm_nse), r.status_now, ("**" + r.status_flip + "**") if r.changes else r.status_flip,
                f3(r.mean_kge), p(r.flip_kge), p(r.flip_holm_kge), p(r.wilcoxon_holm_kge)] for _, r in d.iterrows()])


def t_b5():
    d = pd.read_csv(C / "b5_baselines.csv")
    L = ["6 h", "12 h", "18 h", "24 h", "48 h", "72 h", "120 h"]
    return md(["Sample", "Model", "n"] + L, [[r.protocol, r.model, r.n] + [f"{r[k]:.3f}" for k in L] for _, r in d.iterrows()])


def b1(kind, met="nse"):
    f = C / f"b1_{'gains' if kind == 'gains' else 'contrasts'}.csv"
    if not f.exists():
        return "PENDING"
    d = pd.read_csv(f)
    d = d[d.metric == met]
    leads = ["days 1-5", "24 h", "72 h", "120 h"]
    cell = lambda q: f"{f3(q['mean'])} {iv(q.g5, q.g95)}, H {iv(q.h5, q.h95)}"  # noqa: E731
    if kind == "gains":
        g = ["ii - i", "iii - ii", "iii - i"]
        i = d.set_index(["protocol", "model", "lead", "gain"])
        return md(["Protocol", "Model", "Lead", "Accuracy (ii - i)", "Resolution (iii - ii)", "Total (iii - i)"],
                  [[PN[p], m, l] + [cell(i.loc[(p, m, l, x)]) for x in g] for p in PN for m in d[d.protocol == p].model.unique() for l in leads])
    r = ["gefs", "coarse", "native"]
    d = d.assign(key=d.contrast + d.gauges.map({"all": "", "nested": ", nested gauges"}))
    i = d.set_index(["protocol", "key", "lead", "rain"])
    return md(["Protocol", "Contrast", "Lead", "GEFSv12 (i)", "AORC at 0.25 degree (ii)", "Native AORC (iii)"],
              [[PN[p], k, l] + [cell(i.loc[(p, k, l, x)]) for x in r] for p in PN for k in d[d.protocol == p].key.unique() for l in leads])


tables = dict(OPERATORS=t_operators, TWO=t_two, B2=t_b2, B3=t_b3, B3NSE=lambda: t_b3g("nse"), B3KGE=lambda: t_b3g("kge"), B4=t_b4, B5=t_b5, B1GAINS=lambda: b1("gains"), B1CON=lambda: b1("con"), B1CONKGE=lambda: b1("con", "kge"))
parts = {}
text = T.read_text()
T1 = T.with_name("report_text_b1.md")  # written after the B1 runs: body, then a line "@@ROWS", then table rows
bt, br = T1.read_text().split("\n@@ROWS\n") if T1.exists() else ("**Not finished:** the inference runs with observed rain are still running.", "")
text = text.replace("{{B1TEXT}}", bt.strip()).replace("{{B1ROWS}}", br.strip())
for block in text.split("\n@@@ ")[1:]:
    name, body = block.split("\n", 1)
    for k, fn in tables.items():
        if "{{" + k + "}}" in body:
            body = body.replace("{{" + k + "}}", fn())
    parts[name.strip()] = body.strip() + "\n"


def sub(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:60])
    src = src.replace(old, new)


sub(src[: src.index("**Conventions**")], parts["HEAD"] + "\n")
sub("- Nothing was retrained. No existing file was changed.", "- Nothing was retrained. Changed existing files: `scripts/section5/style.py` (model name GNN-Instant; optional output folder), `scripts/section5/fig9_gauge_grids.py` (text size) and `RUNLOG.md`.")
sub("\n## A2. Routing gain", "\n" + parts["A1.5"] + "\n---\n\n## A2. Routing gain")
i, j = src.index("**Two gauges carry much of the random"), src.index("The routing gain stays clearly positive without them.")
src = src[:i] + parts["A2.TWO"] + "\n" + src[j:]
k = src.index("## Sentences the new results change (Part A)")
tail = src[k:]
src = src[:k] + parts["NEW"] + "\n---\n\n"
tail = tail.replace("## Sentences the new results change (Part A)", "## Sentences the new results change")
rows = dict(r.split("|", 2)[1:] for r in parts["ROWS"].strip().splitlines())
out, seen = [], set()
for line in tail.splitlines():
    n = line.split("|")[1] if line.startswith("| ") else None
    if n in rows and n not in seen:
        line = f"|{n}|{rows[n]}"
        seen.add(n)
    out.append(line)
    if n == " 23 ":
        out += [f"|{a}|{b}" for a, b in rows.items() if int(a) > 23]
src += "\n".join(out) + "\n"
sub("captions of Figures 3, 4, 6 and 7 (90%).", "captions of Figures 3, 4, 6 and 7 (90%), lines 659-668 (message passing).")
assert "{{" not in src
(REPO / "reports/revision2_facts.md").write_text(src)
print("written", len(src.splitlines()), "lines; PENDING" if "PENDING" in src else "lines")

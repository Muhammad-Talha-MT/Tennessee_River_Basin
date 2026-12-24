"""Figure 2 of the paper (model architecture), redrawn as vectors in the style of the published raster: (a) runoff estimation with the two outputs
(simulated runoff; correction) and their training stages, (b) river illustration of routing and gauge insertion. A schematic: no data.
Run: python scripts/revision2/fig2_architecture.py. Writes figures/revision2/fig4_model.{pdf,png}."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.interpolate import splev, splprep

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8})
OUT = Path(__file__).resolve().parents[2] / "figures/revision2"
BLUE, DOT, ORANGE, K = "#1E88E5", "#0B6BFF", "#FF5A00", "#000000"
STAGE = {"A": "#00695C", "B": "#6A1B9A"}
W, H = 7.2, 3.5
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, H))
ax.axis("off")
texts = []


def box(x0, y0, x1, y1, ec=K, lw=0.9, z=2):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec=ec, lw=lw, zorder=z))


def text(x, y, s, size=8, **kw):
    kw = dict(ha="center", va="center", linespacing=1.15) | kw
    texts.append(ax.text(x, y, s, fontsize=size, zorder=9, **kw))


def arrow(a, b, color=K, lw=1.0, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_width=2.2,head_length=4.5", color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=6, **kw))


box(0.05, 0.06, 2.72, 3.44)
box(2.78, 0.06, 7.15, 3.44)
text(0.13, 3.26, "(a) Runoff estimation", 9, ha="left", weight="bold")
text(2.88, 3.26, "(b) Downstream routing", 9, ha="left", weight="bold")
# panel (a)
cx = 1.39
text(0.71, 2.88, "AORC history +\nGEFSv12 rain", 7.5)
text(2.0, 2.88, "Static attributes +\nvisible gauge history", 7.5)
ax.plot([0.71, 0.71, 2.0, 2.0], [2.70, 2.56, 2.56, 2.70], color=K, lw=1.0)
arrow((cx, 2.56), (cx, 2.38))
box(0.94, 2.12, 1.84, 2.38)
text(cx, 2.25, "LSTM(128)")
arrow((cx, 2.12), (cx, 1.94))
box(0.80, 1.46, 1.98, 1.94)
text(cx, 1.77, "Learned\nmessage passing", 7.8)
text(cx, 1.545, "3 graph layers", 7)
text(0.35, 1.70, "NHDPlus\nlinks", 7.5)
arrow((0.62, 1.70), (0.80, 1.70))
ax.plot([cx, cx], [1.46, 1.36], color=K, lw=1.0)
ax.plot([0.725, 2.05], [1.36, 1.36], color=K, lw=1.0)
for x, s, lab in ((0.725, "A", "Runoff trained on\nNWM simulations\n(all reaches)"), (2.05, "B", "Correction trained on\nobserved discharge\n(gauges)")):
    arrow((x, 1.36), (x, 1.05))
    box(x - 0.615, 0.60, x + 0.615, 1.05, ec=STAGE[s], lw=1.3)
    text(x, 0.825, lab, 7)
    text(x + (-0.08 if s == "A" else 0.08), 1.20, f"Stage {s}", 7.5, color=STAGE[s], weight="bold", ha="right" if s == "A" else "left")
    ax.plot([x, x], [0.60, 0.42], color=K, lw=1.0)
P = lambda x, y: (2.78 + (x - 505) * (7.15 - 2.78) / 1302, 3.44 - (y - 54) * 3.38 / 754)  # published raster pixels -> inches
tip = P(550, 738)
ax.plot([0.725, 2.05], [0.42, 0.42], color=K, lw=1.0)
ax.plot([2.05, 2.3], [0.42, 0.42], color=K, lw=1.0)
arrow((2.28, 0.42), (tip[0] - 0.01, 0.42))


def river(pts, w0, w1, dots=()):
    p = np.array([P(*q) for q in pts])
    tck, _ = splprep(p.T, s=0, k=min(3, len(p) - 1))
    x, y = splev(np.linspace(0, 1, 120), tck)
    for i in range(119):
        ax.plot(x[i:i + 2], y[i:i + 2], color=BLUE, lw=w0 + (w1 - w0) * i / 118, solid_capstyle="round", zorder=3)
    for d in dots:
        ax.plot(*P(*d), "o", color=DOT, ms=4.6, mec="white", mew=0.7, zorder=5)


# main stem and tributaries (source -> outlet)
river([(673, 351), (720, 370), (755, 405), (790, 428), (830, 433), (877, 432)], 1.8, 2.4, [(673, 351), (755, 405)])
river([(877, 432), (930, 437), (978, 450), (1020, 465), (1070, 467), (1139, 454), (1235, 455), (1309, 463), (1370, 476), (1468, 460), (1569, 463), (1669, 459), (1720, 466), (1772, 457)], 2.4, 2.4,
      [(978, 450), (1139, 454), (1309, 463), (1468, 460), (1669, 459)])
river([(538, 181), (570, 200), (597, 232), (640, 257)], 0.8, 1.4, [(597, 232)])
river([(647, 145), (642, 162), (652, 182), (655, 212), (640, 257), (645, 310), (673, 351)], 0.8, 1.8, [(652, 182)])
river([(538, 291), (565, 312), (597, 320), (653, 331)], 0.8, 1.4, [(597, 320)])
river([(904, 170), (890, 192), (855, 206), (832, 235), (797, 257), (750, 291), (720, 335), (725, 375)], 0.8, 1.8, [(855, 206), (750, 291)])
river([(862, 176), (852, 188), (855, 206)], 0.8, 1.1)
river([(774, 203), (775, 217), (789, 230), (797, 257)], 0.8, 1.2, [(789, 230)])
river([(565, 420), (610, 432), (642, 449), (677, 470)], 0.8, 1.4, [(642, 449)])
river([(553, 520), (580, 502), (618, 494), (677, 470), (715, 463), (757, 470)], 0.8, 1.6, [(618, 494)])
river([(550, 738), (572, 700), (588, 632), (653, 584), (718, 540), (733, 508), (757, 470), (780, 456), (830, 433)], 1.0, 2.2, [(588, 632), (653, 584), (733, 508), (780, 456)])
river([(647, 665), (668, 630), (712, 600), (721, 579), (724, 536)], 0.8, 1.5, [(721, 579)])
river([(726, 633), (722, 606), (721, 579)], 0.7, 1.1)
river([(895, 600), (915, 575), (943, 566), (985, 560), (1025, 552), (1056, 532), (1056, 500), (1075, 466)], 0.8, 1.9, [(943, 566), (1056, 532)])
river([(928, 679), (945, 655), (970, 645), (974, 619), (1000, 590), (1025, 552)], 0.8, 1.4, [(974, 619)])
river([(1047, 660), (1046, 640), (1033, 617), (1014, 598), (1006, 583)], 0.8, 1.3, [(1033, 617)])
river([(1218, 628), (1235, 610), (1262, 603), (1277, 577), (1300, 550), (1342, 535), (1363, 516), (1380, 495), (1397, 472)], 0.8, 1.9, [(1277, 577), (1363, 516)])
river([(1291, 690), (1300, 665), (1289, 636), (1291, 605), (1277, 577)], 0.8, 1.2, [(1289, 636)])
river([(1435, 641), (1405, 625), (1373, 586), (1342, 555), (1345, 531)], 0.8, 1.4, [(1373, 586)])
for a, b in (((1040, 467), (1073, 467)), ((1218, 454), (1252, 455)), ((1755, 460), (1790, 457))):
    arrow(P(*a), P(*b), color=DOT, lw=1.6)
vis, wit = P(877, 433), P(1569, 463)
ax.add_patch(FancyArrowPatch((vis[0] + 0.05, vis[1] + 0.06), (wit[0] - 0.075, wit[1] + 0.05), connectionstyle="arc3,rad=-0.17", arrowstyle="-|>,head_width=2.4,head_length=5", color=ORANGE, lw=1.5, ls=(0, (4, 2.2)), zorder=6))
ax.plot(*vis, "o", ms=9.5, mfc=ORANGE, mec=K, mew=1.3, zorder=8)
ax.plot(*wit, "o", ms=9.5, mfc="white", mec=K, mew=1.3, zorder=8)
ax.plot([vis[0], vis[0]], [vis[1] + 0.07, P(0, 396)[1]], color=K, lw=1.0, zorder=7)
text(*P(892, 345), "Visible\ngauge", 8)
text(*P(1601, 360), "Withheld\ngauge", 8)
text(*P(1240, 194), "Manning-type routing", 9)
text(*P(1237, 335), "Gauge insertion", 8.5, color=ORANGE)
text(*P(960, 742), "Gauge head forecast − routed flow", 8)
arrow(P(800, 714), (vis[0] - 0.025, vis[1] - 0.09))
fig.canvas.draw()
bb = [t.get_window_extent() for t in texts]
print("text overlaps:", [(texts[i].get_text(), texts[j].get_text()) for i in range(len(bb)) for j in range(i) if bb[i].overlaps(bb[j])], "min size", min(t.get_fontsize() for t in texts))
for e in ("pdf", "png"):
    fig.savefig(OUT / f"fig4_model.{e}", dpi=300, facecolor="white")

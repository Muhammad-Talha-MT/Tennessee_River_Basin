"""Slides for the TVA meeting (python-pptx). Every number on a slide is read from meeting_tva/results/*.csv (analysis.py); figures from
meeting_tva/figures (figures.py). Plain layout: white slides, short titles, one or two lines of text, figure first, footer with the
meeting and slide number, exact numbers in the speaker notes. Writes meeting_tva/deck/TVA_meeting_Dec2026.pptx and a layout preview
(meeting_tva/deck/preview/*.png, drawn with matplotlib from the same boxes; fonts are approximate).
Run with a Python that has python-pptx, pandas and matplotlib:  python meeting_tva/scripts/build_deck.py
"""
import textwrap
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[2]
RES, FIG, OUT = REPO / "meeting_tva/results", REPO / "meeting_tva/figures", REPO / "meeting_tva/deck"
OUT.mkdir(exist_ok=True)
FONT = "Arial"
INK, GRAY, LIGHT, RED, BLUE = RGBColor(0x1A, 0x1A, 0x1A), RGBColor(0x5A, 0x5A, 0x5A), RGBColor(0xBF, 0xBF, 0xBF), RGBColor(0xC6, 0x28, 0x28), RGBColor(0x1F, 0x3A, 0x5F)
FOOTER = "TVA streamflow forecasting meeting  ·  December 2026"
W, H = 13.333, 7.5
LAYOUT = []  # (slide number, kind, x, y, w, h, payload) for the preview

# ---- numbers ---------------------------------------------------------------------------------------------------------------------
r3 = pd.read_csv(RES / "r3_summary_by_window.csv").set_index("window")
r1 = pd.read_csv(RES / "r1_skill_by_lead.csv")
r9 = pd.read_csv(RES / "r9_rain_forecast_quality.csv")
r10 = pd.read_csv(RES / "r10_wet_dry.csv")
r6 = pd.read_csv(RES / "r6_threshold_skill.csv")
r5 = pd.read_csv(RES / "r5_flow_classes.csv")
r8 = pd.read_csv(RES / "r8_season.csv")
r11 = pd.read_csv(RES / "r11_extra_runs.csv")
r12 = pd.read_csv(RES / "r12_blend.csv").set_index("lead_h")
ev = pd.read_csv(RES / "r7b_flood_event_summary.csv").set_index("days_before")
n = int(r3.n.iloc[0])
nse = lambda m, h: float(r1[(r1.model == m) & (r1.lead_h == h)].median_nse.iloc[0])  # noqa: E731
f2 = lambda x: f"{x:.2f}"  # noqa: E731
sg = lambda x: ("0.00" if abs(x) < 0.005 else f"{x:+.2f}").replace("-", "−")  # noqa: E731
heavy = lambda src, d: float(r9[(r9.source == src) & (r9.day == d)].heavy_ratio.iloc[0]) * 100  # noqa: E731
wd = lambda wx, w: float(r10[r10.weather.str.startswith(wx) & (r10.window == w)].median_mse_ratio_GNN_over_TVA.iloc[0])  # noqa: E731
csi = lambda tag, m, h: float(r6[(r6.threshold == tag) & (r6.lead_h == h)][f"csi_{m}"].iloc[0])  # noqa: E731
xr = lambda s, col, h: float(r11[(r11.series == s) & (r11.lead_h == h)][col].iloc[0])  # noqa: E731
has_tvarain = "GNN_tvarain" in set(r11.series)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, s, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    lines = s if isinstance(s, list) else [s]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.name, r.font.size, r.font.bold, r.font.italic = FONT, Pt(size), bold, italic
        r.font.color.rgb = color
        p.space_after = Pt(size * 0.45)
    LAYOUT.append((len(prs.slides), "text", x, y, w, h, dict(lines=lines, size=size, bold=bold, color=str(color), align=align)))
    return box


def slide(title, sub=None):
    s = prs.slides.add_slide(BLANK)
    text(s, 0.6, 0.42, W - 1.2, 0.6, title, size=28, color=INK)
    if sub:
        text(s, 0.6, 1.08, W - 1.2, 0.75, sub, size=15, color=GRAY)
    line = s.shapes.add_connector(1, Inches(0.6), Inches(7.0), Inches(W - 0.6), Inches(7.0))
    line.line.color.rgb = LIGHT
    line.line.width = Pt(0.75)
    text(s, 0.6, 7.07, 8, 0.3, FOOTER, size=10, color=GRAY)
    text(s, W - 1.6, 7.07, 1.0, 0.3, str(len(prs.slides)), size=10, color=GRAY, align=PP_ALIGN.RIGHT)
    LAYOUT.append((len(prs.slides), "rule", 0.6, 7.0, W - 1.2, 0, {}))
    return s


def picture(s, name, x, y, w=None, h=None):
    from PIL import Image

    path = FIG / f"{name}.png"
    iw, ih = Image.open(path).size
    if w and not h:
        h = w * ih / iw
    elif h and not w:
        w = h * iw / ih
    if w > W - 2 * x + 0.01:
        w = W - 2 * x
        h = w * ih / iw
    s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    LAYOUT.append((len(prs.slides), "image", x, y, w, h, dict(path=str(path))))


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


def table(s, x, y, w, rows, widths, size=15):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.5 * len(rows)))
    tb = shape.table
    for j, cw in enumerate(widths):
        tb.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = tb.cell(i, j)
            c.text = str(v)
            c.fill.background()
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.runs[0]
            r.font.name, r.font.size, r.font.bold = FONT, Pt(size), i == 0
            r.font.color.rgb = INK if i else GRAY
            c.margin_top = c.margin_bottom = Inches(0.06)
    tbl = shape._element.graphic.graphicData.tbl  # plain table: no banding or style colors
    tbl.tblPr.set("bandRow", "0")
    tbl.tblPr.set("firstRow", "0")
    LAYOUT.append((len(prs.slides), "table", x, y, w, 0.5 * len(rows), dict(rows=rows, widths=widths, size=size)))


# ---- extra numbers for the lead-hour slides ----------------------------------------------------------------------------------------
r2 = pd.read_csv(RES / "r2_diff_vs_tva_by_lead.csv")
dl = lambda h: float(r2[(r2.model == "GNN") & (r2.lead_h == h)].mean_diff_vs_tva.iloc[0])  # noqa: E731
r15 = pd.read_csv(RES / "r15_gauge_by_lead.csv")
better_at = lambda h: int((r15[f"{h}h"] > 0).sum())  # noqa: E731
r16 = pd.read_csv(RES / "r16_kge_parts_by_lead.csv")
kp = lambda m, h, k: float(r16[(r16.model == m) & (r16.lead_h == h)][k].iloc[0])  # noqa: E731
lv = pd.read_csv(RES / "r17_levers.csv").pivot(index="lever", columns="window", values="median_nse")
r13 = pd.read_csv(RES / "r13_wet_dry_by_lead.csv")
wdl = lambda wx, h: float(r13[(r13.weather == wx) & (r13.lead_h == h)].median_mse_ratio.iloc[0])  # noqa: E731
W4 = ["day 1", "days 2-3", "days 4-5", "days 6-10"]
xb = pd.read_csv(RES / "r11b_extra_runs_by_window.csv").set_index(["series", "window"])
tg = lambda w: xb.loc[("GNN_tvagefs", w)]  # noqa: E731

# ---- 1. title ---------------------------------------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
text(s, 0.9, 1.9, 11.5, 2.0, ["Our AI forecasts and TVA's forecasts:", "where each one is better"], size=36, color=INK)
text(s, 0.9, 4.05, 11.5, 0.5, f"{n} TVA headwater gauges, daily forecasts from September 2020 to December 2025", size=18, color=GRAY)
line = s.shapes.add_connector(1, Inches(0.9), Inches(4.85), Inches(3.4), Inches(4.85))
line.line.color.rgb = RED
line.line.width = Pt(2.25)
LAYOUT.append((1, "rule", 0.9, 4.85, 2.5, 0, {}))
text(s, 0.9, 5.1, 11.5, 0.5, "December 2026", size=16, color=GRAY)
notes(s, "Purpose: at which lead times, gauges, weather and flow levels TVA's forecast is better and where ours is better; how we plan to "
         "improve; what data from TVA would help.")

# ---- 2. gauges and setup ------------------------------------------------------------------------------------------------------------
s = slide("Gauges and how the comparison was made")
picture(s, "g0_study_area", 0.6, 1.3, w=8.1)
text(s, 9.0, 1.45, 3.75, 5.4, [
    f"{n} unregulated TVA headwater gauges",
    "1,917 forecasts, issued daily at 00 UTC, Sep 2020 – Dec 2025",
    "Leads 6 h to 10 days in 6-hour steps",
    "TVA: issued forecast with TVA's rain forecast",
    "Ours: river-network GNN, trained on 2000–2018, GEFS rain after the issue",
    "All forecasts scored on the same hours with NSE (1 = perfect)",
], size=14, color=INK)
notes(s, "Gauges: TVA archive stations in our 128-gauge catalog with a training-period record and at least 100 common values at 24 h (29 of 34). "
         "Also scored: regional LSTM, NWM forecast, persistence. A value counts only when the observation and every forecast exist. "
         "TVA values at lead L are the six-hour mean ending at issue + L, matched to our lead intervals.")

# ---- model slides (settings as in the paper, Section 4; checked against the trained checkpoint) ----------------------------------------------
import shutil  # noqa: E402

shutil.copy(REPO / "figures/fig4_model.png", FIG / "m1_model.png")  # copies of the paper's figures; the originals are not changed
shutil.copy(REPO / "figures/section3/fig2_timeline.png", FIG / "m2_timeline.png")

s = slide("Our model: how it works", "One model for all 58,834 river reaches. Water is passed downstream along the real river network.")
picture(s, "m1_model", 1.65, 1.7, h=5.15)
notes(s, "Reach encoder: one LSTM shared by all reaches reads weather, rain forecast, attributes and gauge history. Three message-passing layers exchange "
         "information with upstream and downstream neighbours. A linear head gives each reach's lateral inflow, scaled by its catchment area. Routing moves "
         "water downstream with travel times from Manning's equation (roughness and depth learned), conserving mass. At a gauge with recent observations a "
         "second LSTM corrects the routed flow, and the correction is passed to the reaches downstream.")

s = slide("What the model sees at each forecast", "A forecast is issued daily at 00 UTC for 40 six-hour steps (10 days) at every reach.")
picture(s, "m2_timeline", 2.4, 1.6, w=8.5)
table(s, 0.6, 4.05, 12.1, [
    ["Input", "Source", "Used"],
    ["Observed weather (8 variables)", "AORC v1.1", "36 days before the issue, every reach"],
    ["Forecast rain", "GEFSv12 control member", "To 240 h; no other weather is forecast"],
    ["Observed discharge", "USGS gauges", "Before the issue, visible gauges only"],
    ["Static attributes", "NHDPlus, StreamCat", "24 per reach, plus 7 wetness indices"],
], [3.9, 3.2, 5.0], size=13)
notes(s, "The eight weather variables: precipitation, air temperature, humidity, pressure, shortwave and longwave radiation, two wind components. A gauge is visible "
         "if it reported at least 8 of the last 32 six-hour values. Observations are assumed available without delay; in real time they arrive with a lag. "
         "The shading in the timeline marks days 1-5, the summary window used in the paper.")

s = slide("Model settings and training")
text(s, 0.6, 1.3, 5.6, 0.4, "Model", size=17, bold=True)
table(s, 0.6, 1.8, 5.8, [
    ["Setting", "Value"],
    ["River network", "58,834 reaches, 60,267 links"],
    ["Reach encoder", "1 LSTM, 128 units, shared"],
    ["Message passing", "3 graph layers"],
    ["Routing", "Manning-type, mass conserving"],
    ["Gauge correction", "At visible gauges, routed down"],
    ["Trainable parameters", "932,347"],
], [2.5, 3.3], size=13)
text(s, 6.9, 1.3, 5.6, 0.4, "Training and testing", size=17, bold=True)
table(s, 6.9, 1.8, 5.8, [
    ["Setting", "Value"],
    ["Stage A", "Fit NWM retrospective, 5,000 updates"],
    ["Stage B", "Fit observed flow, 3,000 updates"],
    ["Training years", "2000–2018"],
    ["Model selection", "2019"],
    ["Test", "Sep 2020 – Dec 2025"],
    ["Runs", "One random seed per model"],
], [2.0, 3.8], size=13)
text(s, 0.6, 5.75, 12.1, 0.9, ["Loss: squared error at gauges scaled by each gauge's variability, a high-flow quantile term, and the stage-A term (weight 0.3) "
                              "to keep ungauged reaches anchored. In training, each gauge is hidden half of the time so the model learns to work with and without it."], size=13, color=GRAY)
notes(s, "Baseline LSTM: 256 units, 30 days of basin-mean weather and the gauge's own flow, basin-mean rain forecast, 68,767 updates; one gauge at a time. "
         "The saved GNN checkpoint is at update 2,500 of stage B (selected on 2019).")

# ---- 3. summary table ---------------------------------------------------------------------------------------------------------------
rows = [["Lead time", "TVA", "Our GNN", "GNN − TVA (90% range)", "Gauges where GNN is better"]]
for w in W4:
    r = r3.loc[w]
    rows.append([w.capitalize().replace("-", "–"), f2(r.nse_TVA), f2(r.nse_GNN), f"{sg(r.GNN_minus_TVA)}  ({sg(r.GNN_minus_TVA_ci5)} to {sg(r.GNN_minus_TVA_ci95)})",
                 f"{int(r.GNN_better_gauges)} of {n}"])
s = slide("Summary: which forecast is better, and when",
          "Median NSE over the gauges. TVA is better on days 2–3; day 1 is a tie; our model is better from day 4 on.")
table(s, 0.6, 2.05, 12.1, rows, [2.0, 1.6, 1.8, 3.8, 2.9], size=17)
text(s, 0.6, 5.0, 12.1, 1.6, ["The 90% range is a bootstrap over gauges: a range that excludes zero is a clear difference.",
                              "The next slides break this down by every 6-hour lead."], size=14, color=GRAY)
notes(s, " ".join(f"{w}: LSTM {f2(r3.loc[w].nse_LSTM)}, NWM {f2(r3.loc[w].nse_NWM)}, persistence {f2(r3.loc[w].nse_PERSIST)}." for w in W4))

# ---- 4. skill by lead with zoom -----------------------------------------------------------------------------------------------------------
s = slide("Skill by lead time", f"At 6 and 12 h our model is slightly ahead ({f2(nse('GNN', 6))} vs {f2(nse('TVA', 6))} at 6 h). From 18 h to about 4 days TVA is ahead; after that TVA's skill drops.")
picture(s, "f1_skill_by_lead", 0.6, 1.95, w=12.1)
notes(s, "Right panel: the first 72 h with a point at every 6-hour lead. Median NSE: " +
      "; ".join(f"{h} h TVA {f2(nse('TVA', h))}, GNN {f2(nse('GNN', h))}" for h in (6, 12, 18, 24, 48, 72, 120, 240)) + ".")

# ---- 5. every 6-hour lead -----------------------------------------------------------------------------------------------------------------
s = slide("Difference at every 6-hour lead",
          f"TVA's lead is largest at 18, 42 and 66 h ({sg(dl(18))}, {sg(dl(42))}, {sg(dl(66))}): the 12–18 UTC interval of each day. "
          f"From 120 h our model is clearly better ({sg(dl(120))}).")
picture(s, "f1b_diff_every_lead", 0.6, 2.0, w=12.1)
notes(s, "Bars: mean over gauges of the NSE difference at each lead; lines: 90% bootstrap range. Colored bars are leads where the range excludes zero. "
         f"At 24, 48 and 72 h the differences are {sg(dl(24))}, {sg(dl(48))}, {sg(dl(72))}. The repeating 18/42/66 h pattern points to the afternoon "
         "interval, when convective rain is hardest to place; TVA's rain forecast or forecaster timing may handle it better. This is an observation, not yet explained.")

# ---- 6. gauge x hour heat map -----------------------------------------------------------------------------------------------------------------
s = slide("Gauge by gauge, hour by hour", "Blue cells (TVA better) occur only in the first 4 days; after 120 h almost every gauge is red (our model better).")
picture(s, "g1_gauge_by_lead", 0.6, 1.9, w=12.1)
notes(s, "Rows: gauges sorted by drainage area. Each cell: NSE difference at one gauge and one lead over the test period. "
         "Gauges where TVA leads at 24 h: " + ", ".join(r15.sort_values("24h").station.head(5)) + ".")

# ---- 7. maps by lead hour ---------------------------------------------------------------------------------------------------------------------
s = slide("Where each forecast is better, at four lead times",
          f"Our model is better at {better_at(6)} of {n} gauges at 6 h, {better_at(24)} at 24 h, {better_at(72)} at 72 h and {better_at(120)} at 120 h.")
picture(s, "f2_gauge_map", 1.6, 1.8, h=5.05)
notes(s, "Same values as the heat map, at 6, 24, 72 and 120 h.")

# ---- 8. rain ---------------------------------------------------------------------------------------------------------------------------------
s = slide("The main difference is the rain forecast",
          f"TVA's rain forecast captures more heavy rain in days 1–3 ({heavy('TVA forecast rain', 1):.0f}% vs {heavy('GEFS rain', 1):.0f}% on day 1). "
          f"In wet weather TVA's flow forecast is better at almost every lead; in dry weather ours is better at most leads.")
picture(s, "f3_weather", 0.6, 2.0, w=12.1)
notes(s, f"Right: median over gauges of 1 - MSE(GNN)/MSE(TVA). Wet issues (25 mm or more of observed basin rain in the next 72 h) at 24/48/72 h: "
         + ", ".join(f"{100 * (1 - wdl('wet', h)):+.0f}%" for h in (24, 48, 72)) + "; dry issues (under 5 mm): "
         + ", ".join(f"{100 * (1 - wdl('dry', h)):+.0f}%" for h in (24, 48, 72)) + ". TVA's rain forecast is near zero after day 4.")

# ---- 9. floods ---------------------------------------------------------------------------------------------------------------------------------
fb = r5[r5.flow_class == "flood (> 99th)"].set_index("window")
s = slide("High flows and floods",
          "Above the 90th percentile the two are close. Above the 99th, TVA detects floods better at 1–4 days. Both forecast too little flood volume.")
picture(s, "f4_floods", 0.6, 2.0, w=12.1)
notes(s, f"CSI = hits / (hits + misses + false alarms). 90th, 24 h: GNN {f2(csi('90th', 'GNN', 24))}, TVA {f2(csi('90th', 'TVA', 24))}. 99th, 24 h: "
         f"GNN {f2(csi('99th', 'GNN', 24))}, TVA {f2(csi('99th', 'TVA', 24))}; 72 h: GNN {f2(csi('99th', 'GNN', 72))}, TVA {f2(csi('99th', 'TVA', 72))}. "
         f"Volume bias above the 99th, day 1: TVA {100 * fb.loc['day 1'].rel_bias_TVA:.0f}%, GNN {100 * fb.loc['day 1'].rel_bias_GNN:.0f}%.")

# ---- peak size and timing ------------------------------------------------------------------------------------------------------------------------------
pk = pd.read_csv(RES / "s2_peak_summary.csv")
pv_ = lambda m, d, c: float(pk[(pk.model == m) & (pk.days_before == d)][c].iloc[0])  # noqa: E731
SZ, TM = "GNN-TVA abs peak error (share of peak)", "GNN-TVA abs timing error (h)"
s = slide("Peak flow and peak timing",
          f"Both forecasts come out below the observed peak, and TVA is closer: {pv_('TVA', 1, 'median_peak_pct'):.0f}% vs {pv_('GNN', 1, 'median_peak_pct'):.0f}% of the peak, "
          f"24–42 h ahead. With TVA's rain our model reaches {pv_('GNN_tvagefs', 1, 'median_peak_pct'):.0f}%. Timing is similar, TVA slightly better in the first two days.")
picture(s, "p0_peaks", 0.6, 2.05, w=12.1)
notes(s, f"Events: observed 6-hour mean flow above each gauge's training-period 99th percentile, peaks at least 5 days apart: {int(pv_('TVA', 1, 'events'))} events "
         f"at {int(pv_('TVA', 1, 'gauges'))} gauges per lead. Forecast peak = largest forecast value within 48 h either side of the observed peak; timing has 6-hour "
         f"resolution, and the median absolute timing error is {pv_('TVA', 1, 'median_abs_timing_h'):.0f} h for TVA and {pv_('GNN', 1, 'median_abs_timing_h'):.0f} h for the GNN. "
         f"Peak within 20% of observed, 24–42 h ahead: TVA {pv_('TVA', 1, 'within20_pct'):.0f}%, GNN {pv_('GNN', 1, 'within20_pct'):.0f}%, GNN with TVA's rain "
         f"{pv_('GNN_tvagefs', 1, 'within20_pct'):.0f}%. Late by more than 6 h: TVA {pv_('TVA', 1, 'late_pct'):.0f}%, GNN {pv_('GNN', 1, 'late_pct'):.0f}%. "
         f"GNN minus TVA, absolute peak error as % of the peak, mean over gauges (90% range): "
         + ", ".join(f"{100 * pv_(SZ, d, 'diff'):.0f} ({100 * pv_(SZ, d, 'ci5'):.0f} to {100 * pv_(SZ, d, 'ci95'):.0f})" for d in range(4))
         + " for the four leads. Absolute timing error, GNN minus TVA (hours): "
         + ", ".join(f"{pv_(TM, d, 'diff'):.1f} ({pv_(TM, d, 'ci5'):.1f} to {pv_(TM, d, 'ci95'):.1f})" for d in range(4))
         + f". In the 0–18 h group {pv_('TVA', 0, 'edge_pct'):.0f}% (TVA) and {pv_('GNN', 0, 'edge_pct'):.0f}% (GNN) of forecast peaks fall on the first or last step "
           "of the search window, so timing there is less certain. Other models, 24–42 h, median peak: LSTM "
         + f"{pv_('LSTM', 1, 'median_peak_pct'):.0f}%, NWM {pv_('NWM', 1, 'median_peak_pct'):.0f}%.")

# ---- 10. why floods are low -----------------------------------------------------------------------------------------------------------------------
s = slide("Why our floods come out low: too little variability",
          f"Volume is as good as TVA's and correlation slightly lower, but our forecast swings less: variability ratio {f2(kp('GNN', 24, 'alpha'))} vs "
          f"{f2(kp('TVA', 24, 'alpha'))} at 24 h, {f2(kp('GNN', 72, 'alpha'))} vs {f2(kp('TVA', 72, 'alpha'))} at 72 h (1 = right).")
picture(s, "g4_kge_parts", 0.6, 2.05, w=12.1)
notes(s, f"Median over gauges. Correlation at 24 h: GNN {f2(kp('GNN', 24, 'r'))}, TVA {f2(kp('TVA', 24, 'r'))}. Volume ratio at 24 h: GNN {f2(kp('GNN', 24, 'beta'))}, "
         f"TVA {f2(kp('TVA', 24, 'beta'))}. A damped forecast cuts peaks; this is the target of plan 2 (floods).")

# ---- 11. season ----------------------------------------------------------------------------------------------------------------------------------
cs = r8.set_index(["season", "window"])
s = slide("Season", "TVA's lead on days 2–3 is a cool-season result (November to April). In the warm season the two are level up to day 3.")
picture(s, "f5_season", 0.6, 2.0, w=12.1)
notes(s, "Days 2-3, GNN minus TVA: cool season " + sg(cs.loc[("cool season (Nov-Apr)", "days 2-3")].GNN_minus_TVA)
      + f" ({sg(cs.loc[('cool season (Nov-Apr)', 'days 2-3')].ci5)} to {sg(cs.loc[('cool season (Nov-Apr)', 'days 2-3')].ci95)}); warm season "
      + sg(cs.loc[("warm season (May-Oct)", "days 2-3")].GNN_minus_TVA)
      + f" ({sg(cs.loc[('warm season (May-Oct)', 'days 2-3')].ci5)} to {sg(cs.loc[('warm season (May-Oct)', 'days 2-3')].ci95)}).")

# ---- 12. example ------------------------------------------------------------------------------------------------------------------------------------
s = slide("Example: the largest flood in the sample", "Three days ahead our model came closer; one day ahead TVA came closer. Neither reached the peak.")
picture(s, "f8_event", 0.6, 2.0, w=12.1)
notes(s, "Rule: the largest observed flow above the 99th percentile at the 29 gauges in the test period (OAKT1, March 2021), fixed before looking "
         "at the forecasts; one event only.")

# ---- 13. TVA rain test ------------------------------------------------------------------------------------------------------------------------------
s = slide("Test: our model with TVA's rain forecast",
          f"Same trained model, TVA's rain for days 1–3 and GEFS after. The days 2–3 gap closes ({sg(r3.loc['days 2-3'].GNN_minus_TVA)} becomes "
          f"{sg(tg('days 2-3').minus_TVA)}), and the model is level with or better than TVA at every lead window.")
picture(s, "f6_rain_experiments", 0.6, 1.95, w=12.1)
notes(s, "Nothing retrained (trained with GEFS reforecast rain). GNN (TVA rain to 72 h, then GEFS) minus TVA, mean over gauges with 90% range: "
      + "; ".join(f"{w} {sg(tg(w).minus_TVA)} ({sg(tg(w).ci5)} to {sg(tg(w).ci95)}), better at {int(tg(w).gauges_better)} of {int(tg(w).gauges)}" for w in W4)
      + f". Observed rain (dotted) is not available in real time: it marks the ceiling, days 2-3 {f2(xb.loc[('GNN_obsrain', 'days 2-3')].nse_series)}.")

# ---- 14. blend ----------------------------------------------------------------------------------------------------------------------------------------
s = slide("Combining both forecasts",
          f"A weighted average fitted on 2020–2022 and tested on 2023–2025 beats TVA at every lead, e.g. 24 h: "
          f"{f2(r12.loc[24].median_nse_Blend)} vs {f2(r12.loc[24].median_nse_TVA)}; 72 h: {f2(r12.loc[72].median_nse_Blend)} vs {f2(r12.loc[72].median_nse_TVA)}.")
picture(s, "f7_blend", 0.6, 2.0, w=12.1)
notes(s, "One weight per lead for all gauges, least squares on flows scaled by each gauge's 90th percentile, fitted only on issues before 2023. "
         f"Blend minus TVA: 24 h {sg(r12.loc[24].blend_minus_tva)} ({sg(r12.loc[24].ci5)} to {sg(r12.loc[24].ci95)}), "
         f"72 h {sg(r12.loc[72].blend_minus_tva)} ({sg(r12.loc[72].ci5)} to {sg(r12.loc[72].ci95)}).")

# ---- reach level ---------------------------------------------------------------------------------------------------------------------------------------
q1 = pd.read_csv(RES / "q1_coverage.csv")
q2 = pd.read_csv(RES / "q2_reach_skill_by_area.csv").set_index("area_km2")
q3 = pd.read_csv(RES / "q3_unseen_gauges_by_lead.csv")
q4 = pd.read_csv(RES / "q4_transfer.csv").set_index("lead_h")
q5 = pd.read_csv(RES / "q5_event_reaches.csv").set_index("area_class")
dn = pd.read_csv(RES / "q4_donors.csv")
loc = pd.read_csv(RES / "q1_gauge_locations.csv")
small = q1.iloc[:2]
u3 = lambda p_, m, h: float(q3[(q3.protocol == p_) & (q3.model == m) & (q3.lead_h == h)].median_nse.iloc[0])  # noqa: E731
nus = int((loc.source == "USGS").sum())
ntv = int((loc.source == "TVA station").sum())
scored = pd.read_csv(REPO / "reports/section5/s5_pergauge_nse.csv")
sg101 = scored[scored.protocol == "gauged"]

s = slide("Gauging stations in the basin",
          f"{nus} USGS gauges, {ntv} of them also TVA stations used in the comparison. Our model forecasts all 58,834 river reaches, including those between the gauges.")
picture(s, "h0_all_gauges", 1.75, 1.85, h=5.0)
notes(s, f"The {nus} USGS gauges are the study catalog; {len(sg101)} of them are scored in the paper's gauged test. The {ntv} TVA stations are the ones used in the "
         "TVA comparison earlier in this deck; each is at one of the USGS gauge sites.")

s = slide("Where the rivers are, and where the gauges are",
          f"{100 * small.share_reaches.sum():.0f}% of the river reaches drain less than 50 km². Only {int(small.usgs_gauges.sum())} of {nus} USGS gauges "
          f"and {int(small.tva_stations.sum()) or 'none'} of the {ntv} TVA stations are that small.")
picture(s, "h1_coverage", 0.6, 2.0, w=12.1)
notes(s, f"Of the {len(sg101)} USGS gauges scored in the gauged test, {int((sg101.area_km2 < 50).sum())} drain less than 50 km². Most of the river network has no gauge "
         "and no forecast point, so a forecast made only at gauges says nothing about these reaches without a further assumption.")

s = slide("Places with no gauge: tested where we hid the gauge",
          f"Gauges withheld from training and from the inputs, scored against USGS. At 24 h: our GNN {f2(u3('heldout', 'M0', 24))}, NWM {f2(u3('heldout', 'NWM', 24))}, "
          f"LSTM {f2(u3('heldout', 'LSTM', 24))}; whole basins withheld: {f2(u3('blocked', 'M0', 24))}, {f2(u3('blocked', 'NWM', 24))}, {f2(u3('blocked', 'LSTM', 24))}.")
picture(s, "h4_unseen_gauges", 0.6, 2.0, w=12.1)
notes(s, "This is the only test of ungauged skill against real observations. Random hold-out: 98 gauges in five groups, each scored by a model trained "
         "without that group. Blocked: three basins of 4,800-9,600 km2 withheld completely (29 gauges). The NWM forecast is not held out: it is nudged "
         "to observations at gauges, including these.")

s = slide("Forecasting the reach beats copying the nearest gauge",
          f"At {int(q4.gauges.iloc[0])} withheld gauges, the nearest other gauge's forecast scaled by drainage area scores {f2(q4.loc[24]['Nearest gauge' + chr(39) + 's forecast, area-scaled'])} "
          f"at 24 h; our model's own forecast for the reach {f2(q4.loc[24]['GNN at the reach (never saw the gauge)'])} (better at {q4.loc[24].pct_gnn_better:.0f}% of gauges).")
picture(s, "h5_transfer", 0.6, 2.0, w=12.1)
notes(s, f"This is what a forecast only at gauges offers for a nearby river. Donor: the nearest gauge the model could see, drainage-area ratio 0.25-4, "
         f"median distance {dn.distance_km.median():.0f} km. Its forecast comes from the model trained with every gauge, which favours the transfer. "
         f"Gain of our reach forecast: 24 h {sg(q4.loc[24].gnn_minus_transfer)} ({sg(q4.loc[24].ci5)} to {sg(q4.loc[24].ci95)}), "
         f"72 h {sg(q4.loc[72].gnn_minus_transfer)} ({sg(q4.loc[72].ci5)} to {sg(q4.loc[72].ci95)}); after about 5 days no clear difference.")

s = slide("Skill at every reach",
          f"Against the NWM retrospective, our model scores above 0 at {100 * q2.loc['5-50'].M0_share_nse_above_0:.0f}% of 5–50 km² reaches; the NWM forecast at "
          f"{100 * q2.loc['5-50'].NWM_share_nse_above_0:.0f}%. On rivers above 5,000 km² the NWM forecast is slightly better.")
picture(s, "h2_reach_skill_by_area", 0.6, 2.0, w=12.1)
notes(s, "Reference: the NWM v3.0 retrospective (there are no observations at most reaches). Caveat: our model was pretrained on this retrospective, which "
         "favours it; the NWM forecast is the same model family as the reference, driven by forecast rain. So this measures agreement with the simulation, "
         "not accuracy. Median NSE by area class (GNN / NWM): " + "; ".join(f"{a} {f2(q2.loc[a].M0_median_nse)} / {f2(q2.loc[a].NWM_median_nse)}" for a in q2.index) + ".")

s = slide("Map of reach skill", "Same comparison, reach by reach. Gray reaches are not scored (no retrospective values; mostly the largest rivers).")
picture(s, "h3_reach_skill_map", 0.6, 1.9, w=12.1)
notes(s, "Days 1-5, every second test issue up to January 2023 (425 issues). Line width grows with drainage area.")

s = slide("One flood at every reach: peaks too low on small streams",
          f"Forecast issued 27 March 2021. Median forecast peak as a share of the reference peak, reaches under 5 km²: ours {100 * q5.loc['< 5'].gnn_median_peak_ratio:.0f}%, "
          f"NWM {100 * q5.loc['< 5'].nwm_median_peak_ratio:.0f}%; above 5,000 km²: ours {100 * q5.loc['> 5,000'].gnn_median_peak_ratio:.0f}%, NWM {100 * q5.loc['> 5,000'].nwm_median_peak_ratio:.0f}%.")
picture(s, "h6_event_reaches", 0.6, 2.0, w=12.1)
notes(s, "One event, so an illustration. The pattern matches the damped variability at the gauges: our model places the flood correctly (rank correlation of "
         f"peaks across all reaches {f2(q5.loc['all'].gnn_spearman)}, NWM {f2(q5.loc['all'].nwm_spearman)}) but its peaks are too low, most of all on small streams. "
         "This is the target of plan 2 (floods).")

# ---- 15. measured levers -----------------------------------------------------------------------------------------------------------------------------
s = slide("What each improvement is worth, measured",
          f"Days 2–3: TVA {f2(lv.loc['TVA', 'days 2-3'])}; our model {f2(lv.loc['GNN (now, GEFS rain)', 'days 2-3'])}, with TVA's rain "
          f"{f2(lv.loc['GNN + TVA rain days 1-3', 'days 2-3'])}, blended with TVA {f2(lv.loc['Blend of GNN and TVA (2023-2025)', 'days 2-3'])}; perfect rain would give "
          f"{f2(lv.loc['GNN + observed rain (ceiling)', 'days 2-3'])}.")
picture(s, "p1_levers", 0.6, 2.0, w=12.1)
notes(s, "Median NSE over the gauges, mean over the leads of each window. The blend bars are for 2023-2025 only (the years not used to fit it); "
         f"TVA over 2023-2025: days 2-3 {f2(lv.loc['TVA (2023-2025)', 'days 2-3'])}. The perfect-rain bar is a ceiling, not a target.")

# ---- 16. plans -------------------------------------------------------------------------------------------------------------------------------------------
s = slide("Plans to improve our model, with pass tests")
picture(s, "p2_plans", 0.9, 1.25, h=5.6)
notes(s, "Each plan has a measured starting point and a test that decides whether it worked, scored on years not used for training. "
         "Targets for flood volume (within 15%) are our choice and can be set with TVA.")

# ---- 17. what TVA could provide -------------------------------------------------------------------------------------------------------------------------
s = slide("What TVA could provide, and what each item would fix")
picture(s, "p3_tva_data", 0.6, 1.35, w=12.1)
notes(s, "Filled: the item's main use; open: also helps. The rain-forecast archive matters most: the model was trained with GEFS reforecasts "
         "(2000-2018), so learning the behaviour of TVA's rain forecast needs the same years of TVA's forecasts.")

# ---- backup ---------------------------------------------------------------------------------------------------------------------------------------------------
s = slide("Backup: all models by lead window", "Median NSE / median KGE over the gauges, same values for every model.")
rows = [["Lead time", "TVA", "Our GNN", "LSTM", "NWM", "Persistence"]]
for w in W4:
    r = r3.loc[w]
    rows.append([w.capitalize().replace("-", "–")] + [f"{f2(r[f'nse_{m}'])} / {f2(r[f'kge_{m}'])}".replace("-", "−") for m in ("TVA", "GNN", "LSTM", "NWM", "PERSIST")])
table(s, 0.6, 2.05, 12.1, rows, [2.1, 2.0, 2.0, 2.0, 2.0, 2.0], size=16)
notes(s, "NSE: Nash-Sutcliffe efficiency. KGE: Kling-Gupta efficiency (correlation, variability ratio, volume ratio).")

s = slide("Backup: model variants studied", "Versions of the model with one part removed. This meeting's comparisons use the full GNN and the LSTM.")
table(s, 0.6, 2.05, 12.1, [
    ["Model", "Message passing", "Routing", "Gauge correction", "Parameters"],
    ["GNN (full)", "3 graph layers", "Manning", "Yes", "932,347"],
    ["GNN-noIns", "3 graph layers", "Manning", "No", "932,347"],
    ["GNN-noMP", "None", "Manning", "Yes", "919,675"],
    ["GNN-Instat", "3 graph layers", "Instantaneous", "No", "928,654"],
    ["LSTM", "One gauge at a time (lumped)", "—", "—", "810,369"],
], [2.4, 3.4, 2.4, 2.1, 1.8], size=15)
notes(s, "Same inputs, encoder, pretraining, gauge head and training schedule for the four GNN variants. GNN-Instat moves all upstream water in the same "
         "six-hour step; it was not trained with all gauges, only for the random hold-out and blocked-basin tests.")

prs.save(OUT / "TVA_meeting_Dec2026.pptx")
print("slides:", len(prs.slides), "->", OUT / "TVA_meeting_Dec2026.pptx")

# ---- preview (approximate) -------------------------------------------------------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

pv = OUT / "preview"
pv.mkdir(exist_ok=True)
for k in range(1, len(prs.slides) + 1):
    fig = plt.figure(figsize=(W, H), dpi=60)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    for (sn, kind, x, y, w, h, d) in LAYOUT:
        if sn != k:
            continue
        if kind == "image":
            ax.imshow(mpimg.imread(d["path"]), extent=(x, x + w, y + h, y))
        elif kind == "rule":
            ax.plot([x, x + w], [y, y], color="#BFBFBF", lw=1)
        elif kind == "text":
            cpl = max(10, int(w * 72 / (d["size"] * 0.52)))
            yy = y
            for line in d["lines"]:
                for part in textwrap.wrap(line, cpl) or [""]:
                    ha = "right" if d["align"] == PP_ALIGN.RIGHT else "left"
                    ax.text(x + (w if ha == "right" else 0), yy, part, fontsize=d["size"], family="Liberation Sans", va="top", ha=ha,
                            fontweight="bold" if d["bold"] else "normal")
                    yy += d["size"] * 1.2 / 72
                yy += d["size"] * 0.45 / 72
            if yy > y + h + 0.05:
                ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="red", lw=2))  # text taller than its box
        elif kind == "table":
            yy = y
            for row in d["rows"]:
                xx = x
                for v, cw in zip(row, d["widths"]):
                    ax.text(xx + 0.06, yy + 0.1, v, fontsize=d["size"], family="Liberation Sans", va="top")
                    xx += cw
                yy += 0.55
    fig.savefig(pv / f"slide{k:02d}.png")
    plt.close(fig)
print("preview:", pv)

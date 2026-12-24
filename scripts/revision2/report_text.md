
@@@ HEAD
# Revision 2: added analyses

Status: Parts A, B and C are complete. Nothing was retrained. Part D (retraining) has not been started; it needs a separate go-ahead (estimate at the end of the results).

Decisions of the authors used here: the current insertion operator stays the main result, and the incremental operator is an inference-only sensitivity test (A1.5); all gauges stay in the main results, and the routing gain is also given without the two influential gauges (A2).

@@@ A1.5
### A1.5 Sensitivity test: incremental against current operator, by lead
The main result keeps the current operator. The incremental operator was run in the same trained models, so this is an **inference-only** test. Mean difference in NSE from GNN-noIns, 40 nested gauges, random hold-out, 90% intervals (all 40 leads: `reports/revision2/a1_4_operators.csv`; code `scripts/revision2/infer_a.py`, `a1_a3.py`):

{{OPERATORS}}

- **Sign: it changes.** With the current operator the mean is negative from 18 to 84 h. With the incremental operator it is positive at every one of these leads except 60 h (-0.003). Most of the negative values are not clear on their own: only at 60 h does the gauge interval of the current operator exclude zero, and its HUC-8 interval does not.
- **Size: it changes little at 6 h and more at 12-18 h.** The 6 h gain is +0.065 instead of +0.054; at 12 h it is +0.034 instead of +0.009. Over days 1-5 it is +0.011 [-0.001, +0.025] instead of -0.003, still not distinguishable from zero.
- **Lead range: it becomes longer.** In the first three days, both intervals lie above zero at 6 h only with the current operator, and at 6, 12 and 18 h with the incremental one. At 24 h (+0.013) the gauge interval excludes zero but the HUC-8 interval just includes it. From about 5 days on the two operators give nearly the same result, with the same small gains (about +0.01) between 120 and 174 h.

**Interpretation.** Counting each upstream error once makes insertion useful for about 18-24 h instead of 6 h, and removes the loss that follows. It does not turn insertion into a multi-day benefit. A model trained with this operator could behave differently; that was not tested.

@@@ A2.TWO
### A2.1 Routing gain with and without the two influential gauges
Two gauges have by far the largest NSE gains. They were identified after seeing the results, so all gauges stay in the main result and the reduced sample is a sensitivity check. Contrast GNN-noIns - GNN-Instant, random hold-out, days 1-5 (`scripts/revision2/b2_b5.py two`, `reports/revision2/routing_two_gauges.csv`):

{{TWO}}

Wilcoxon p (not Holm-corrected): NSE < 0.001 in both samples; KGE 0.0006 with all gauges and 0.0014 without the two.

| | USGS 0351706800 | USGS 03597860 |
|---|---|---|
| Name | Cheoah River near Bearpen Gap, NC | Duck River at Shelbyville, TN |
| Drainage area | 532.7 km2 | 1,108.5 km2 |
| HUC-8, random fold | 06010204, fold 2 | 06040002, fold 4 |
| Travel-time ratio R (learned; untrained) | 3.48; 1.19 | 5.92; 9.07 |
| Routing gain, NSE | +0.808 | +0.611 |
| Routing gain, KGE | +0.179 | +0.172 |
| NSE of GNN-noIns; GNN-Instant | -1.60; -2.41 | -2.78; -3.39 |
| NSE of GNN; LSTM; NWM | -1.52; -1.54; -0.58 | -2.49; -1.65; -0.81 |
| Variability ratio alpha, GNN-Instant to GNN-noIns | 1.52 to 1.15 | 2.42 to 2.23 |
| RMSE reduction by routing at 24 h (median of the 98 gauges: 4.3%) | 13.7% | 10.2% |
| Reservoir storage upstream (GAGES-II normal storage), rank of 98 | 370, 4th | 84, 7th |
| Public remark on regulation (GAGES-II) | Santeetlah Dam, 10.3 mi upstream; water is diverted to a powerplant and bypasses the gauge | Normandy Reservoir, regulated since January 1976 |

**What explains them.** Both are strongly regulated rivers, and every model fails there: they are the only two gauges where the days 1-5 NSE of GNN is below -1.
- At the Cheoah River gauge much of the natural flow never passes the gauge. The models do not know this and overestimate volume about 2.5 times.
- The Duck River gauge has the steadiest flow of all 98 (lowest standard deviation and coefficient of variation).
- NSE divides the squared error by the observed variance, which is very small at both. A moderate cut in error (10-14% in RMSE) therefore becomes a gain of 0.6-0.8 in NSE. Routing helps by smoothing peaks that a dam has already removed, not by making these forecasts good: NSE stays far below zero.
- About 20 of the test issues hold roughly 78% of the reduction in squared error at 24 h.
- Across all 98 gauges, routing gain rises weakly with upstream reservoir storage (Spearman +0.25, HUC-8 [+0.13, +0.38]).

The cause is an inference from the public site descriptions and the flow statistics; it was not tested with the models. Sources: `scripts/revision2/two_gauges_public.py`, `reports/revision2/a2_gauges.csv`.

By class, days 1-5 mean NSE gain with all gauges and without the two: R classes (< 0.5, 0.5-1, 1-2, 2-4, > 4) -0.010, +0.004, +0.029, +0.050, +0.068 against -0.010, +0.004, +0.029, +0.016, +0.041; area classes (< 200, 200-600, 600-2,000, > 2,000 km2) +0.005, +0.041, +0.055, +0.019 against +0.005, +0.015, +0.035, +0.019.

@@@ NEW
## C1. Main result figure
**Done:** `figures/revision2/fig5_contrasts.pdf` and `.png` (7.2 in wide), drawn by `scripts/revision2/figs_c.py c1` from `reports/revision2/b4_signflip.csv`. Current insertion operator, all gauges. The means and gauge intervals are those of Table 8. Insertion in the blocked basins is left out.

Suggested caption: "Mean paired differences over days 1-5 in (a) NSE and (b) KGE for the distributed framework against the regional LSTM and for each network mechanism. Thick bars: 90% gauge-bootstrap intervals; thin bars: 90% HUC-8 bootstrap intervals. The gray band in (a) is the equivalence margin of +-0.02 NSE. Routing was not tested in the gauged protocol. Insertion is not shown for the blocked basins, because no evaluation gauge there has a visible gauge upstream."

**Interpretation.** Routing in the random hold-out is the only mechanism with a gain clear of zero in NSE that is not within the 0.02 margin. In KGE, routing is positive in both hold-outs with both kinds of interval.

---

## B1. Network mechanisms under observed rain
{{B1TEXT}}

---

## B2. KGE components for routing and message passing
**Answer: in the blocked basins, the KGE gain of routing (+0.045) comes mainly from variability.** The exact split is +0.038 from alpha, +0.007 from r and 0.000 from beta. Timing or shape (r) contributes a little, and volume nothing.

Mean paired change, days 1-5 (`scripts/revision2/b2_b5.py b2`, `reports/revision2/b2_kge_components.csv`). For |1 - alpha| and |1 - beta|, negative = better. "KGE change from ..." splits the KGE difference exactly into the three components (average over all orders of exchanging them); the three rows add up to the KGE row.

{{B2}}

**Interpretation.** Routing brings the spread of the forecast flows closer to the observed spread, and in the random hold-out it also improves correlation. Alpha is a statistic of spread, not of timing, so the blocked KGE gain is not evidence of better timing. Message passing has no component effect in the random hold-out. In the blocked basins it improves variability but slightly lowers correlation, which explains a KGE gain without an NSE gain.

---

## B3. Each blocked basin separately
**Answer: the three basins disagree, so the blocked mean hides real differences.** Routing raises NSE in B1 (+0.031, 9 of 12 gauges) but lowers the mean in B2 (-0.039, although 7 of 11 gauges improve) and B3 (-0.023, 3 of 6). Its KGE gain appears in B1 and B2 and not in B3.

Mean difference (gauges improved / n), days 1-5. No tests, because of the few gauges (`scripts/revision2/b2_b5.py b3`, `reports/revision2/b3_blocks.csv`):

{{B3}}

GNN - GNN-noIns is listed for completeness; it is not a test of insertion in blocked basins.

Per-gauge days 1-5 NSE (`reports/revision2/b3_gauges.csv`):

{{B3NSE}}

Per-gauge days 1-5 KGE:

{{B3KGE}}

**Interpretation.** The advantage over the LSTM in the blocked basins comes from B1 (12 of 12 gauges) and partly B3; in B2 the LSTM is better at 7 of 11 gauges. With three basins, no statement about blocked basins in general is safe.

---

## B4. Cluster-aware tests
**Answer: two of the 22 NSE contrasts change status, both in the blocked basins** (GNN - NWM and GNN-noMP - LSTM, from Different to Inconclusive). Routing in the random hold-out stays Different in NSE (Holm p = 0.013). **Its KGE gain does not stay significant** (Holm p = 0.110 instead of 0.005), nor does the blocked KGE gain (0.78 instead of 0.006).

With 7 subbasins there are 2^7 = 128 sign patterns, so the smallest possible two-sided p is 2/128 = 0.0156. After Holm correction over 8 contrasts the smallest value for the first contrast is 0.125. **No blocked contrast can reach 0.05 with this test, whatever its size.** The two changes above therefore show that the design has too few subbasins, not that the effects are absent.

Two-sided sign-flip test on the mean difference, whole HUC-8 subbasins, 10,000 permutations (exact for 7 clusters), Holm within protocol. "Holm now" = the published Wilcoxon test. Status keeps the rule of Section 3.6 with the test exchanged (`scripts/revision2/b2_b5.py b4`, `reports/revision2/b4_signflip.csv`):

{{B4}}

In the gauged protocol all KGE contrasts except GNN - GNN-noIns stay significant.

**Interpretation.** The main NSE result, routing at randomly withheld gauges, survives a test that respects clustering. The KGE results for routing should be described with their intervals, which exclude zero, and not with the published p-values, which treat gauges as independent.

---

## C2 to C5. Other figures
**C2, `fig7_upstream`.** Panels (a) and (b) are kept; panel (c) shows nested gauges in the random hold-out at 6-48 h. Same data (`reports/section5/s5_5a_position_by_lead.csv`), script `scripts/revision2/figs_c.py c2`. Add to the caption: "(c) The nested gauges of (b) at leads of 6-48 h."

**C3, `figS7b_percentile_gauges`.** Companion of `figS7_top_gauges`, which is unchanged. Fixed rule: the gauges closest to the 10th, 50th and 90th percentile of GNN days 1-5 NSE in the random hold-out (`reports/revision2/c3_percentile_gauges.csv`).

| Percentile | Percentile value | USGS | Area | GNN | LSTM | NWM |
|---|---|---|---|---|---|---|
| 10th | 0.122 | 0344894205 | 39 km2 | 0.125 | 0.107 | -0.188 |
| 50th | 0.397 | 03518500 | 307 km2 | 0.398 | 0.323 | 0.284 |
| 90th | 0.561 | 03490000 | 1,739 km2 | 0.559 | 0.526 | 0.362 |

Panel NSE is for that lead over the whole test period; the curves show 60 days around the largest observed discharge. All three models miss most of the largest peak at the 10th and 50th percentile gauges. The figure uses the random hold-out, while `figS7_top_gauges` uses the gauged protocol; say so in the caption.

**C4, `fig4_model` (Figure 2 of the paper).** Redrawn as vectors, because the current figure is a bitmap (`scripts/revision2/fig2_architecture.py`). Panel (b) keeps the river illustration. Panel (a) now shows the two runoff outputs, both going to routing, marked Stage A and Stage B. Suggested caption text: "Stage A trains the runoff output on NWM simulations at all reaches. Stage B adds the correction, trained on observed discharge at gauges; all parameters stay trainable and the NWM loss is kept at weight 0.3. The correction multiplies the runoff, and the simulated and the corrected runoff are routed separately." Source: `src/tva_flood/hydro/model.py`, `network_flows`; Section 3.5.

**C5, name "GNN-Instant".** The name stood in the text of three current figures. New versions are in `figures/revision2/`; the files in `figures/` were not overwritten.

| Changed figure (pdf and png) | Where the name appears |
|---|---|
| `fig5_contrasts` | replaced by C1; the new figure names the mechanism, not the variant |
| `fig6_map_contrasts` | title of panel (c) |
| `fig9_gauge_contrast_leads` | label of the third row |

The other figures were searched and do not contain the name. New figures use it from the start. Code changes: `scripts/section5/style.py` (the name) and `scripts/section5/fig9_gauge_grids.py` (text size). **Still "GNN-Instat", for you to change with the text:** the tables `table3_skill`, `table_skill_1_10d`, `table_skill_by_lead`, `tableS6_contrasts` (`reports/section5/*.tex`, and the copies in `reports/section5_assets/`), in the paper line 477, Tables 4, 5 and 8 and the caption of Figure 5, and in the supplement Texts S3 to S5 and Table S3.

Every figure was opened and checked: no clipped or overlapping text, fonts embedded, width 7.2 in (`fig6_map_contrasts` keeps its 7.0 in). The gauge counts inside `fig9_gauge_contrast_leads` are now 7 pt (6.5 pt before).

---

## B5. Simple baselines
**Answer: both baselines are weak after the first hours, and the learned models beat them clearly.** Persistence has a median NSE of 0.790 at 6 h, 0.085 at 24 h and is below zero from 48 h. The lagged upstream gauge reaches only 0.184 at 6 h.

Median NSE. "Nearest upstream" = nearest visible upstream gauge, scaled by the drainage-area ratio and lagged by the travel time of A3. After the lag has passed it holds the last observed value, so no future observation is used (`scripts/revision2/b2_b5.py b5`, `reports/revision2/b5_baselines.csv`):

{{B5}}

NOT AVAILABLE for 3 of the 40 nested gauges: their upstream gauges report no recent discharge at any test issue. All models on this sample are scored at the same 37 gauges. The baseline covers at least 60% of the scored issues at each of them.

**Interpretation.** At the nested gauges GNN is better than the lagged upstream gauge at 35 of 37 gauges at 6 h and at all 37 from 18 h on. The skill of the model there does not come simply from copying the upstream gauge. At 6 h in the gauged protocol, persistence (0.790) is close to the LSTM (0.804) and below GNN (0.919).

---

## Part D. Retraining: estimate only, not started
- **D1**, two more seeds, stage B only: 4 variants x 2 seeds x (5 folds + 3 blocked basins) = 64 models. At 7-12 GPU-hours each (Text S5): about 450-770 GPU-hours, or 5-8 days on four GPUs. The random hold-out alone is 40 models, about 280-480 GPU-hours (3-5 days).
- **D2**, optional: 3 stage-A models (GNN and GNN-noIns share one) and 6 stage-B models. Stage B is about 42-72 GPU-hours; stage A comes on top, NOT AVAILABLE as a measured time for this configuration.

@@@ ROWS
| 15 | 670-672 | Update | routing +0.033 | keep +0.033 as the main result and add "Two strongly regulated gauges (USGS 0351706800 and 03597860), where all models have NSE below -0.5, account for much of this mean; without them it is +0.019 [+0.009, +0.028] (n = 96). The median, +0.026 [+0.017, +0.034], changes little (+0.024)." |
| 20 | 840-845 | Update | either effect "could contribute"; removing them "may give insertion more value" | "In a sensitivity test without retraining, we counted each correction once. At the nested gauges the difference became +0.065 [+0.047, +0.083] at 6 h, +0.034 [+0.020, +0.047] at 12 h, and +0.025 [+0.012, +0.038] at 18 h, and most of the later negative differences disappeared. Over days 1-5 it remained small (+0.011 [-0.001, +0.025]). Because the models were trained with the overlapping corrections, this test shows the sensitivity of the result and not the skill of a model trained with the other scheme." |
| 22 | 943-944 | Update | "may understate" | "understate, in an inference-only test, by 0.01 NSE at 6 h and about 0.02-0.03 at 12-60 h at nested gauges," |
| 23 | 29-30, 970-974, Key Point 3 (13-14) | Keep | benefit "mainly at a 6 h lead" | no change: this is the main result with the current operator. Optional addition in the Conclusions: "a sensitivity test suggests that counting overlapping corrections once would extend it to about 18-24 h" |
| 24 | 681-684 | Update | KGE "Holm p = 0.005 and 0.006" | "In KGE, routing improves forecasts in both withholding protocols (+0.022 [+0.010, +0.034] in the random hold-out and +0.045 [+0.024, +0.065] in the blocked basins). The HUC-8 intervals also exclude zero, but a permutation test on whole subbasins does not confirm either gain after Holm correction (p = 0.11 and 0.78; with 7 blocked subbasins this test cannot reach 0.05). In the blocked basins the gain comes mainly from variability (+0.038 of +0.045) and not from volume." |
| 25 | 600-603 | Update | Wilcoxon p-values "may be smaller than the data support" | add "We therefore repeated all tests with a sign-flip permutation of whole HUC-8 subbasins. Of the 22 NSE contrasts, two change, both in the blocked basins (GNN - NWM and GNN-noMP - LSTM become inconclusive); with 7 subbasins, the smallest attainable Holm-corrected p-value there is 0.125." |
| 26 | Table 8, blocked rows; note | Update | GNN - NWM and GNN-noMP - LSTM "Different" | keep the status of the stated rule and add a mark: "not confirmed by the subbasin permutation test" |
| 27 | 638-642 | Update | "All four distributed variants have a higher mean NSE than the LSTM there" | add "The advantage is not uniform: GNN is better at all 12 gauges of B1, at 4 of 11 in B2, and at 4 of 6 in B3." |
| 28 | 807-809 | Update | "did not establish a routing benefit in NSE" | add "The basins differ: the mean NSE change was +0.031 in B1, -0.039 in B2, and -0.023 in B3." |
| 29 | 27-28, 964-965 | Update | "In withheld basins it improved Kling-Gupta efficiency" | "In withheld basins it raised mean Kling-Gupta efficiency, mainly through better variability, but its effect on NSE was inconclusive." |
| 30 | 666-668 | Update | message passing in the blocked basins, KGE +0.021 inconclusive | keep; optional: "this change combines better variability with a slightly lower correlation" |
| 31 | Figure 2 caption | Update | one "Lateral inflow" output | see the caption text in section C4 |
| 32 | Figure 4 caption | Update | NSE only, gauge intervals | see the caption text in section C1 |
{{B1ROWS}}

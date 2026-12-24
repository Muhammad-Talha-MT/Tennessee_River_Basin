# Revision 2: added analyses, Part A

Status: Part A only (A4, A1, A2, A3). Parts B, C and D are not started.

**Conventions**
- Models: GNN (M0), GNN-noIns (M1), GNN-noMP (M2), GNN-Instant (M4, called GNN-Instat in the current drafts), LSTM (area-scaled L4), NWM.
- Sample: 1,917 test issues, 2020-09-23 to 2025-12-22, same masks and gauge sets as the paper (101 / 98 / 29). Days 1-5 = mean of the per-gauge scores at 24, 48, 72, 96, 120 h.
- Intervals: 90%, 10,000 resamples, seed 0. "Gauge" = resampling gauges; "HUC-8" = resampling whole subbasins.
- Nothing was retrained. No existing file was changed.
- Source lines: `main.tex` and `supplement.tex` are not in the repository. Paper lines are therefore the line numbers printed in the main PDF, and the page or section for the supplement (it has no printed line numbers).
- Code is in `scripts/revision2/`, tables in `reports/revision2/`, figures in `figures/revision2/`.

**Gate check** (`scripts/revision2/gate.py`): both published values reproduce.

| Contrast | n | Mean | Gauge interval | HUC-8 interval | Published |
|---|---|---|---|---|---|
| Routing, random, days 1-5 | 98 | +0.033 | [+0.016, +0.053] | [+0.015, +0.056] | +0.033 [+0.016, +0.053] |
| Insertion, 40 nested gauges, random, 6 h | 40 | +0.054 | [+0.037, +0.072] | [+0.039, +0.068] | +0.054 [+0.037, +0.072] |

---

## A4. Consistency checks

### A4.1 Two sets of days 1-5 medians
**Answer: only the order of averaging differs.** Issues, masks, checkpoints and gauges are identical (checked: same issue steps, same observations and masks).
- Section 4.1 takes the median over gauges at each lead, then the mean of the five medians (`scripts/v3_common.py`, `days15_of_median`). Text S6 describes this version.
- Section 4.4 takes each gauge's five-lead mean, then the median over gauges (`scripts/section5/s5_rain_source.py:71-74`).

Recomputed on the Section 4.1 definition (`reports/revision2/a4_1_aggregation.csv`):

| Protocol | Model | Forecast rain | Observed rain | Change | Now printed in Section 4.4 |
|---|---|---|---|---|---|
| Gauged | GNN | 0.430 | 0.689 | +0.260 | 0.424 to 0.692 |
| Gauged | LSTM | 0.428 | 0.619 | +0.190 | 0.420 to 0.619 |
| Random | GNN | 0.385 | 0.640 | +0.256 | 0.397 to 0.638 |
| Random | LSTM | 0.367 | 0.546 | +0.179 | 0.377 to 0.547 |
| Blocked | GNN | 0.305 | 0.559 | +0.254 | 0.309 to 0.578 |
| Blocked | LSTM | 0.280 | 0.450 | +0.171 | 0.282 to 0.412 |

Use these values in Section 4.4. The mean paired gains and their intervals (lines 737-739, 743-744) do not depend on this choice and stay as they are. The largest change is the blocked LSTM: 0.450 instead of 0.412.

### A4.2 Confidence level of every band
**Answer: the captions are right (90%, 10,000 resamples). Text S6 is wrong for the lead curves.** The 4,000-resample, 2.5-97.5% intervals come from `scripts/v3_stats.py:175-178` and feed only older figures that are not in the paper.

| Figure | Band or bar | Level | Resamples | Source |
|---|---|---|---|---|
| 3 (skill by lead, lower panels) | mean GNN - LSTM | 90% | 10,000 | `s5_facts.py:254`, `fig4_skill_lead.py:26` |
| 4 (contrasts) | mean difference | 90% | 10,000 | `s5_facts.py:211`, `fig5_contrasts.py:25` |
| 6 (insertion by lead) | mean GNN - GNN-noIns | 90% | 10,000 | `s5_facts.py:273`, `fig7_upstream.py:16` |
| 7 (rain, lower panels) | mean gain | 90% | 10,000 | `s5_rain_source.py:69`, `fig11_rain_source.py:30` |
| S9 (a) | interquartile range of GNN over reaches | not a confidence interval | none | `figS6_headwater.py:78-83` |
| S10 | interquartile range over reaches | not a confidence interval | none | `figS6_headwater.py:111-114` |
| 1, 2, 5, 8, S1-S8, S11-S13 | no interval drawn | - | - | - |

`V.boot_mean` defaults to n = 10,000, seed 0, 5-95% (`scripts/v3_common.py:212`).

### A4.3 Median travel time 10.3 h, median length 34.3 km
**Answer: "on the same river" is not correct for every pair.** Source: `scripts/section5/s5_facts.py:485-501`, `reports/section5/s5_6_travel_times.csv`.
- 44 pairs: each nested evaluation gauge with its upstream catalog gauge of **largest drainage area**. The medians use **43 pairs**; USGS 03473000 with 03471500 has no main-path travel time.
- **36 of 44** are on the same NHDPlus level path (the same river stem). The other **8** have the upstream gauge on a tributary.
- They are consecutive: no other catalog gauge lies between the two gauges of any pair.
- The times are nominal: gauged-protocol GNN at the training-period mean flow, not averages over test issues.

| Pairs | n with a time | Median travel time | Median length |
|---|---|---|---|
| All | 43 | 10.3 h | 34.3 km |
| Same level path | 35 | 14.1 h | 38.7 km |
| Tributary | 8 | 3.4 h | 16.3 km |

17 of the 43 times are below one 6 h step; the interquartile range is 3.8 to 24.6 h.

### A4.4 Headwater counts
**Answer: the 1,048 are headwater reaches without a score; the reach counted twice is COMID 22179420.**
- Figures S7 and S10 count only reaches with a valid NSE (22,124). The other 1,048 fail the scoring rule (at least 100 values, positive mean, standard deviation of at least 0.001 m3/s; `evaluate.py:395`). They are tiny: median area 0.64 km2, median NWM mean flow about 2e-6 m3/s; 158 of them have no catchment polygon.
- COMID 22179420 is a headwater reach with a drainage area of 59 km2. The classes in `s5_facts.py:604` define ">= 50 km2" without excluding headwaters, so it is in panels (a) and (c) of Figure S8.
- Over the whole network, 52,126 of 58,834 reaches are scored. Figure S8 prints class sizes, not scored reaches.

### A4.5 Reaches without a catchment polygon (1,192)
**Answer: confirmed.**
- Local area is 0.01 km2 (`src/tva_flood/hydro/prepare.py:37, 51`).
- They have zero-weight rows and `forcing_available = False` (`src/tva_flood/data/weights.py:6`). In the arrays, all weather inputs are 0 and all validity flags are 0 (checked).
- Their lateral inflow is small but not zero, because the runoff head still gives a value that is multiplied by 0.01 km2 (`src/tva_flood/hydro/model.py:417`): median 0.03 L/s, maximum 4.4 L/s, together 0.01% of the network's lateral inflow (GNN-noIns fold 1, 192 issues). The wording at lines 231-233 is correct.

### A4.6 Near-zero variance in Equation 9
**Answer: a constant is added to the variance, and the variance is not the one the paper describes.**
- The denominator is the **training-period** variance of the reach's NWM discharge plus 1e-4 (m3/s)2 (`src/tva_flood/hydro/train.py:164`; `prepare.py:138-140`). Lines 534-536 say it is computed over the 72 scored steps. **The paper text needs correcting**: the 72 steps apply to the MSE and MSLE only.
- A nearly constant reach therefore has a denominator of 1e-4. The logarithm (`train.py:150`) also bounds its influence.
- The log error uses log(Q + eps), eps = max(1% of mean flow, 1e-4 m3/s) (`samples.py`, `Device.fixed`).
- A reach enters only if at least a quarter of its steps are valid (`train.py:151`).
- 4,933 of 58,834 reaches have no NWM training values at all, so they never enter the loss. "At every reach" (line 536) is therefore not exact: the target exists at 53,901 reaches, 960 of which have exactly zero variance.

### A4.7 Which fold model is used for a reach
**Answer: the fold of the gauge with the smallest catalog basin containing the reach** (`src/tva_flood/hydro/evaluate.py:120-124`, `src/tva_flood/data/tva.py:119-135`).
- 33,099 reaches lie in the basin of at least one withheld gauge, and 15,570 of them in basins of gauges from two or more folds, so this rule matters.
- All 128 catalog gauges are candidates. If the smallest basin belongs to a gauge that is never withheld, or if no basin contains the reach, the gauged model is used (`evaluate.py:231`). This happens for 1,415 reaches that do lie inside some withheld gauge's basin.
- 31,684 reaches use fold models and 27,150 the gauged model, as in the paper. "Inside the upstream areas of randomly withheld gauges" (lines 345-347) should state the smallest-basin rule.

### A4.8 LSTM at all reaches
**Answer: area-weighted basin means, and no discharge history anywhere** (`scripts/lstm_every_reach.py`).
- Weather, validity flags, attributes, antecedent indices and forecast rain are means over the whole upstream basin of the reach, weighted by f_ij x local area / basin area (lines 47-50, 82, 85-91, 93-107, 172).
- Discharge history is zero with flag 0 at all 58,834 reaches, including reaches with a gauge (line 91).
- The output is specific discharge times basin area / 21.6 (line 154). Fold choice is the same as for the GNN (lines 146-148).

### A4.9 Containing-gauge input
**Answer: confirmed for the blocked basins.** No catalog gauge outside a blocked basin contains it, so the input is empty for all 29 blocked evaluation gauges.

Random hold-out, 98 withheld gauges:

| | Gauges |
|---|---|
| A non-withheld gauge lies downstream | 57 |
| ... and it is visible at one or more test issues | 46 |
| ... but it has no recent discharge at any test issue | 11 |

So the input is available at 46 of 98 gauges in practice. The input is the smallest *visible* basin containing the reach (`src/tva_flood/hydro/data.py:141-147`); visible means not withheld and at least 8 of the last 32 six-hour values observed (`samples.py:33-36`).

### A4.10 Reference discharge in Equation 6
**Answer: confirmed.** It is the mean over all 120 steps, 80 before and 40 after the issue time, of the simulation-head lateral inflow, summed over the basin, with no gradient (`src/tva_flood/hydro/channel.py:277-280`; `model.py:421`).

### A4.11 Figure S11
**Answer: the caption is wrong about the period.**
- Rule: the six gauges with the highest GNN days 1-5 NSE (`scripts/section5/s5_top_gauges.py:35-38`).
- Protocol: **gauged** (line 20). The caption does not say so.
- The panel NSE is over the **whole test period** at that lead (lines 33, 47). The curves show only 60 days around the largest observed flow (line 44). The caption says "over the period shown".

---

## A1. Does insertion count upstream errors twice?

**Answer: yes, and it matters.** The double counting explains most of the negative insertion effect after 12 h. Removing it at inference turns the 24 h effect at nested gauges from -0.011 into +0.013 and keeps (slightly raises) the 6 h gain.

### A1.1 Code
The overlap occurs. The correction at every visible gauge is taken against the routed flow **before** any insertion:
- `src/tva_flood/hydro/model.py:433` (before the issue: observed minus routed) and `:435` (after it: gauge-head forecast minus routed);
- `:509` passes `flows["gauge"]`, the routed flow before insertion;
- `:437` routes all corrections together, and `:510-511` add them at full weight;
- `src/tva_flood/hydro/channel.py:194-197, 267-271` build the operator from every gauge to every reach below it, with no check for a gauge in between.

### A1.2 Upstream gauges of the 40 nested gauges (random hold-out)

| Non-withheld upstream gauges | 1 | 2 | 3 | 4 | 6 | 8 | 11 |
|---|---|---|---|---|---|---|---|
| Nested gauges | 13 | 12 | 6 | 4 | 1 | 2 | 2 |

- **14 of 40** have at least one pair of upstream gauges nested on the same path. At 12 of the 14, both gauges of a pair are visible at more than half of the issues; at the other two (USGS 03575100, 03601990) never.
- **3 of the 40** (USGS 03470000, 03503000, 03535400) never have a visible upstream gauge at a test issue, because their upstream gauges report no recent discharge. Insertion cannot act there, so 37 gauges really test it. On those 37 the 6 h gain is +0.058 [+0.040, +0.077].

### A1.3 Insertion gain with and without nested upstream gauges
GNN - GNN-noIns, published forecasts. All 40 leads: `a1_3_gain_by_overlap.csv`.

| Lead | With nested pair (n = 14) | HUC-8 | Improved | Without (n = 26) | HUC-8 | Improved |
|---|---|---|---|---|---|---|
| 6 h | +0.056 [+0.026, +0.083] | [+0.020, +0.080] | 12 | +0.053 [+0.033, +0.077] | [+0.032, +0.073] | 22 |
| 12 h | -0.016 [-0.117, +0.056] | [-0.133, +0.052] | 9 | +0.022 [+0.011, +0.034] | [+0.011, +0.035] | 19 |
| 18 h | -0.051 [-0.166, +0.028] | [-0.179, +0.021] | 8 | +0.023 [+0.009, +0.036] | [+0.007, +0.037] | 21 |
| 24 h | -0.063 [-0.123, -0.013] | [-0.125, -0.013] | 4 | +0.017 [+0.002, +0.032] | [+0.000, +0.036] | 19 |
| 48 h | -0.090 [-0.126, -0.055] | [-0.126, -0.042] | 2 | +0.018 [+0.002, +0.038] | [+0.004, +0.040] | 17 |
| 72 h | -0.046 [-0.066, -0.027] | [-0.066, -0.016] | 1 | +0.020 [-0.000, +0.048] | [-0.001, +0.051] | 16 |
| 120 h | -0.005 [-0.010, -0.001] | [-0.011, -0.001] | 6 | +0.020 [+0.004, +0.041] | [+0.004, +0.044] | 17 |
| Days 1-5 | **-0.045** [-0.064, -0.027] | [-0.062, -0.023] | 3 | **+0.020** [+0.004, +0.041] | [+0.004, +0.044] | 17 |

Difference between the groups, days 1-5: -0.065, HUC-8 [-0.092, -0.037]. The groups also differ in size (median 2,214 against 924 km2), so this comparison alone does not prove the cause. A1.4 does, because it changes only the operator.

### A1.4 Alternative operators, inference only
Trained GNN fold models, all 1,917 issues. The re-run with the current operator matches the published NSE to within 0.0003. **The model was trained with the current operator, so this tests the operator at inference only.** All leads and both groups: `a1_4_operators.csv`.

Mean difference from GNN-noIns, 40 nested gauges [90% gauge interval]:

| Lead | Current | (a) Incremental | (b) Nearest visible only | (c) Observed part only | Insertion switched off |
|---|---|---|---|---|---|
| 6 h | +0.054 [+0.037, +0.072] | +0.065 [+0.047, +0.083] | +0.062 [+0.045, +0.081] | +0.052 [+0.037, +0.067] | -0.003 [-0.013, +0.006] |
| 12 h | +0.009 [-0.027, +0.035] | +0.034 [+0.020, +0.047] | +0.033 [+0.020, +0.046] | +0.016 [-0.010, +0.036] | -0.004 [-0.012, +0.004] |
| 18 h | -0.003 [-0.045, +0.027] | +0.025 [+0.012, +0.038] | +0.025 [+0.011, +0.038] | +0.007 [-0.016, +0.024] | -0.003 [-0.011, +0.004] |
| 24 h | -0.011 [-0.037, +0.011] | +0.013 [+0.001, +0.024] | +0.012 [+0.001, +0.024] | +0.010 [-0.001, +0.020] | -0.003 [-0.012, +0.005] |
| 36 h | -0.025 [-0.056, +0.000] | +0.001 [-0.013, +0.014] | +0.001 [-0.013, +0.014] | +0.004 [-0.001, +0.010] | -0.005 [-0.012, +0.001] |
| 48 h | -0.019 [-0.042, +0.003] | +0.004 [-0.008, +0.019] | +0.004 [-0.008, +0.019] | +0.005 [-0.000, +0.012] | -0.005 [-0.015, +0.003] |
| 60 h | -0.024 [-0.046, -0.002] | -0.003 [-0.016, +0.013] | -0.003 [-0.016, +0.013] | +0.002 [-0.002, +0.006] | -0.007 [-0.016, -0.000] |
| 72 h | -0.003 [-0.021, +0.018] | +0.010 [-0.005, +0.030] | +0.010 [-0.005, +0.030] | +0.002 [-0.003, +0.008] | -0.007 [-0.022, +0.003] |
| 120 h | +0.011 [+0.000, +0.025] | +0.012 [+0.002, +0.027] | +0.012 [+0.002, +0.027] | -0.002 [-0.012, +0.006] | -0.008 [-0.028, +0.004] |
| Days 1-5 | -0.003 [-0.018, +0.015] | +0.011 [-0.001, +0.025] | +0.011 [-0.001, +0.025] | +0.003 [-0.003, +0.010] | -0.006 [-0.020, +0.004] |

HUC-8 intervals for the same rows:

| Lead | Current | (a) Incremental | (b) Nearest | (c) Observed only |
|---|---|---|---|---|
| 6 h | [+0.038, +0.068] | [+0.045, +0.079] | [+0.044, +0.076] | [+0.037, +0.064] |
| 12 h | [-0.022, +0.037] | [+0.015, +0.051] | [+0.015, +0.050] | [-0.009, +0.040] |
| 18 h | [-0.028, +0.022] | [+0.011, +0.037] | [+0.011, +0.036] | [-0.012, +0.026] |
| 24 h | [-0.031, +0.013] | [-0.001, +0.026] | [-0.001, +0.026] | [+0.000, +0.022] |
| 48 h | [-0.041, +0.009] | [-0.008, +0.022] | [-0.008, +0.022] | [-0.000, +0.013] |
| Days 1-5 | [-0.017, +0.019] | [-0.001, +0.027] | [-0.001, +0.027] | [-0.003, +0.010] |

(a) minus the current operator, same weights:

| Lead | 40 nested gauges | 14 with a nested pair | HUC-8 (14) | Improved (of 14) |
|---|---|---|---|---|
| 6 h | +0.010 [+0.003, +0.020] | +0.030 [+0.009, +0.053] | [+0.009, +0.048] | 9 |
| 24 h | +0.023 [+0.008, +0.044] | +0.067 [+0.026, +0.120] | [+0.025, +0.123] | 10 |
| 48 h | +0.024 [+0.010, +0.040] | +0.068 [+0.033, +0.106] | [+0.029, +0.103] | 11 |
| Days 1-5 | +0.013 [+0.006, +0.023] | +0.038 [+0.019, +0.060] | [+0.018, +0.059] | 12 |

At the other 26 gauges, (a), (b) and the current operator are identical, as they should be.

- At the 14 gauges, days 1-5, the effect against GNN-noIns moves from -0.045 to -0.006 [-0.014, +0.001] with (a): the harm goes away, but no multi-day gain appears there.
- Over all 98 gauges, days 1-5: current +0.000 [-0.007, +0.007]; (a) +0.006 [+0.000, +0.012]. In KGE: +0.003 [-0.001, +0.008] and +0.006 [+0.002, +0.010].
- (c) keeps nearly all of the 6 h gain, so that gain comes from observed discharge. It still counts the observed part twice, so its difference from (a) at 12-18 h mixes two effects.

**Interpretation.** The current paper says the overlap "may" understate insertion (lines 836-845, 943-944). This is now shown: with corrections counted once, insertion helps for about 24 h instead of only at 6 h. The multi-day effect stays small.

## A2. Routing gain against travel time

**Answer: yes, the routing gain grows with travel time, and it does not fall again at long travel times.** There is no gain where the upstream travel time is shorter than one step and a clear gain where it is longer. Whether travel time explains more than drainage area is not settled.

**Method** (`infer_a.py travel`, `a2_travel.py`). tau_i is the mean of the pair travel times weighted by f_ij x mean lateral inflow (observation-informed head), from the GNN-noIns model that forecast gauge i. It uses **every 10th test issue: 192 of 1,917**. The untrained version uses n = 0.04, depth coefficient 0.27 and lake speed 1.0 m/s, with the same reference flow and weights.

R = tau / 6 h:

| Protocol | R learned, median [min, max] | R untrained, median [min, max] | Rank correlation of the two (90%, HUC-8) |
|---|---|---|---|
| Random (98) | 1.67 [0.22, 15.1] | 3.08 [0.05, 42.1] | 0.90 [0.83, 0.94] |
| Blocked (29) | 0.93 [0.27, 5.6] | 1.63 [0.05, 14.7] | 0.91 [0.83, 0.95] |

Training shortened the travel times. R and drainage area are closely related (Spearman 0.80 random, 0.86 blocked).

**Mean gain by class, NSE, days 1-5** (all leads, KGE and both versions of R: `a2_classes.csv`):

| R (learned) | Random n | Mean | Gauge | HUC-8 | Improved | Blocked n | Mean | Gauge | HUC-8 | Improved |
|---|---|---|---|---|---|---|---|---|---|---|
| < 0.5 | 10 | -0.010 | [-0.040, +0.014] | [-0.050, +0.014] | 7 | 6 | -0.037 | [-0.123, +0.019] | [-0.152, +0.019] | 3 |
| 0.5-1 | 21 | +0.004 | [-0.019, +0.025] | [-0.020, +0.025] | 12 | 9 | -0.050 | [-0.114, +0.003] | [-0.146, -0.004] | 4 |
| 1-2 | 23 | +0.029 | [+0.015, +0.042] | [+0.018, +0.040] | 19 | 6 | +0.010 | [-0.008, +0.027] | [+0.001, +0.024] | 5 |
| 2-4 | 23 | +0.050 | [+0.006, +0.118] | [+0.005, +0.121] | 17 | 1 | -0.110 | - | - | 0 |
| > 4 | 21 | +0.068 | [+0.026, +0.122] | [+0.025, +0.128] | 19 | 7 | +0.076 | [+0.056, +0.097] | [+0.053, +0.106] | 7 |

| R (untrained) | Random n | Mean | Gauge | HUC-8 | Blocked n | Mean | Gauge | HUC-8 |
|---|---|---|---|---|---|---|---|---|
| < 0.5 | 9 | -0.001 | [-0.017, +0.012] | [-0.022, +0.012] | 6 | -0.046 | [-0.152, +0.022] | [-0.230, +0.016] |
| 0.5-1 | 13 | -0.007 | [-0.043, +0.023] | [-0.036, +0.026] | 6 | -0.037 | [-0.120, +0.028] | [-0.076, +0.023] |
| 1-2 | 16 | +0.063 | [-0.001, +0.161] | [-0.002, +0.165] | 4 | -0.012 | [-0.043, +0.018] | [-0.019, -0.006] |
| 2-4 | 19 | +0.038 | [+0.023, +0.053] | [+0.026, +0.052] | 5 | +0.022 | [-0.028, +0.075] | [-0.028, +0.075] |
| > 4 | 41 | +0.039 | [+0.015, +0.068] | [+0.014, +0.072] | 8 | +0.031 | [-0.010, +0.067] | [-0.043, +0.055] |

Two sides of R = 1 (learned; grouping made after seeing the classes):

| | R < 1 | R >= 1 |
|---|---|---|
| Random | -0.001 [-0.019, +0.016] | +0.048 [+0.025, +0.076] |
| Blocked | -0.045 [-0.094, -0.003] | +0.035 [+0.009, +0.059] |

The blocked-basin average (-0.006) therefore hides a loss at short travel times and a gain at long ones. The blocked classes are small, and one class has a single gauge.

**Spearman correlations with the days 1-5 gain** (90% HUC-8 interval; all leads in `a2_correlations.csv`):

| Test | Random NSE | Blocked NSE | Random KGE | Blocked KGE |
|---|---|---|---|---|
| Gain and R (learned) | +0.31 [+0.12, +0.48] | +0.53 [+0.29, +0.69] | -0.06 [-0.23, +0.14] | +0.03 [-0.28, +0.34] |
| Gain and area | +0.24 [+0.06, +0.40] | +0.60 [+0.50, +0.76] | -0.10 [-0.28, +0.10] | -0.02 [-0.45, +0.29] |
| Gain and R, given area | +0.20 [+0.01, +0.39] | +0.04 [-0.24, +0.41] | +0.04 [-0.15, +0.25] | +0.10 [-0.21, +0.53] |
| Gain and area, given R | -0.01 [-0.21, +0.19] | +0.33 [-0.11, +0.65] | -0.09 [-0.29, +0.10] | -0.10 [-0.62, +0.23] |
| Gain and R (untrained) | +0.25 [+0.06, +0.40] | +0.37 [+0.05, +0.59] | -0.03 [-0.22, +0.17] | +0.05 [-0.23, +0.34] |
| Gain and R (untrained), given area | +0.09 [-0.08, +0.23] | -0.32 [-0.52, +0.06] | +0.09 [-0.13, +0.29] | +0.14 [-0.06, +0.61] |
| Gain and area, given R (untrained) | +0.07 [-0.08, +0.24] | +0.57 [+0.30, +0.77] | -0.13 [-0.33, +0.09] | -0.13 [-0.65, +0.18] |

**Two gauges carry much of the random-hold-out mean (check made after seeing the results).** USGS 0351706800 gains +0.81 and USGS 03597860 +0.61. Both stay in every table above.

| Random, days 1-5 | All 98 | Without the two |
|---|---|---|
| Mean routing gain | +0.033 [+0.016, +0.053] | +0.019 [+0.009, +0.028], HUC-8 [+0.009, +0.029] |
| Median | +0.026 | - |
| Mean by class of R | -0.010, +0.004, +0.029, +0.050, +0.068 | -0.010, +0.004, +0.029, +0.016, +0.041 |
| Mean by area class (< 200, 200-600, 600-2,000, > 2,000 km2) | +0.005, +0.041, +0.055, +0.019 | +0.005, +0.015, +0.035, +0.019 |

The routing gain stays clearly positive without them. The size (+0.033) and the peak at 600-2,000 km2 depend partly on them.

**Interpretation.** Delay matters once water takes longer than one 6 h step to arrive, in both hold-outs. In the random hold-out, learned travel time keeps a weak link with the gain after area is accounted for, but the untrained travel time does not, and in the blocked basins area does at least as well. So the paper can say that the gain appears where travel time exceeds the time step, but not that travel time has been separated from basin size. KGE shows no such pattern.

Figure: `figures/revision2/figA2_routing_travel_time.pdf`. Two gains above the axis are marked with arrows and their values; class means are drawn for classes with at least three gauges.

---

## A3. Insertion gain against gauge-to-gauge travel time

**Answer: the benefit lasts longer where the nearest visible upstream gauge is farther away in travel time, but the link is moderate and varies a lot between gauges.** The size of the 6 h gain is not clearly related to travel time.

**Method** (`a1_a3.py`). At each issue, the nearest visible gauge is the one with the shortest travel time in the GNN fold model that forecasts the target; the time is averaged over issues with a visible upstream gauge. **37 gauges**, because 3 of the 40 never have a visible upstream gauge (A1.2). Median travel time 7.4 h, range 0.9 to 114 h. All four classes have at least 6 gauges, so none were merged.

GNN - GNN-noIns by class, current operator [90% gauge interval]. HUC-8 intervals and all leads: `a3_gain_by_travel_time.csv`.

| Lead | < 6 h (n = 16) | 6-12 h (n = 6) | 12-24 h (n = 6) | > 24 h (n = 9) |
|---|---|---|---|---|
| 6 h | +0.068 [+0.038, +0.101] | +0.081 [+0.066, +0.093] | +0.046 [+0.017, +0.074] | +0.034 [-0.008, +0.078] |
| 12 h | -0.030 [-0.114, +0.027] | +0.056 [+0.022, +0.090] | +0.051 [+0.027, +0.075] | +0.021 [-0.006, +0.042] |
| 18 h | -0.048 [-0.147, +0.021] | +0.035 [+0.010, +0.058] | +0.053 [+0.026, +0.076] | +0.012 [-0.007, +0.029] |
| 24 h | -0.059 [-0.111, -0.015] | +0.010 [-0.010, +0.029] | +0.032 [+0.007, +0.055] | +0.026 [-0.002, +0.056] |
| 36 h | -0.068 [-0.134, -0.015] | -0.026 [-0.067, +0.012] | +0.020 [-0.030, +0.067] | +0.012 [-0.003, +0.026] |
| 48 h | -0.053 [-0.089, -0.021] | -0.028 [-0.065, +0.004] | +0.017 [-0.061, +0.099] | +0.015 [-0.007, +0.042] |
| 60 h | -0.055 [-0.091, -0.023] | -0.032 [-0.065, -0.003] | +0.018 [-0.068, +0.118] | -0.001 [-0.011, +0.010] |
| 72 h | -0.017 [-0.033, -0.002] | -0.019 [-0.045, +0.005] | +0.036 [-0.055, +0.164] | +0.003 [-0.016, +0.031] |

With operator (a), incremental:

| Lead | < 6 h | 6-12 h | 12-24 h | > 24 h |
|---|---|---|---|---|
| 6 h | +0.086 [+0.055, +0.119] | +0.088 [+0.066, +0.115] | +0.060 [+0.030, +0.088] | +0.034 [-0.008, +0.078] |
| 12 h | +0.025 [+0.003, +0.049] | +0.061 [+0.021, +0.105] | +0.066 [+0.042, +0.087] | +0.020 [-0.006, +0.042] |
| 18 h | +0.014 [-0.011, +0.039] | +0.042 [+0.010, +0.075] | +0.068 [+0.050, +0.082] | +0.012 [-0.007, +0.029] |
| 24 h | -0.011 [-0.029, +0.007] | +0.021 [+0.002, +0.040] | +0.049 [+0.035, +0.060] | +0.026 [-0.002, +0.056] |
| 48 h | -0.012 [-0.023, -0.001] | -0.008 [-0.031, +0.011] | +0.045 [-0.005, +0.127] | +0.015 [-0.007, +0.042] |
| 72 h | +0.002 [-0.011, +0.018] | -0.004 [-0.018, +0.008] | +0.060 [-0.009, +0.186] | +0.003 [-0.016, +0.031] |

Duration of the benefit (0 h if there is no gain at 6 h; 240 h if the gain never falls to zero):

| | Current | (a) Incremental |
|---|---|---|
| Spearman with travel time (n = 37) | +0.44, HUC-8 [+0.05, +0.68] | +0.45, HUC-8 [+0.06, +0.68] |
| Median, classes in order | 12, 21, 36, 36 h | 18, 21, 39, 36 h |
| Spearman of the 6 h gain with travel time | -0.17 [-0.55, +0.13] | -0.33 [-0.60, -0.10] |

- Three gauges keep a positive gain to 240 h, and five have no gain at 6 h.
- The strong losses at 12-60 h in the "< 6 h" class are mostly the double counting of A1: with (a) the gain is positive at 12-18 h, and the loss at 24-60 h shrinks from about -0.06 to about -0.015.
- The positive mean at long leads in the 12-24 h class comes with wide intervals; USGS 03597860 alone gains +0.29 over days 1-5.

**Interpretation.** This gives gauge-level support for the statement that the benefit lasts about as long as water takes to travel between gauges, which the paper so far only inferred from two medians. Classes of 6 to 16 gauges are small, and these travel times are learned, not observed.

Figure: `figures/revision2/figA3_insertion_travel_time.pdf`. It shows the current operator.

---

## Sentences the new results change (Part A)

Line numbers are those printed in the main PDF. "Must fix" = the current text is wrong or inconsistent. "Update" = the new results let the text say more, or require softer wording.

| # | Lines | Type | Now | Corrected text |
|---|---|---|---|---|
| 1 | 731-734 | Must fix | GNN 0.424 to 0.692, 0.397 to 0.638, 0.309 to 0.578; LSTM 0.420 to 0.619, 0.377 to 0.547, 0.282 to 0.412 | "The days 1-5 NSE for GNN increases from 0.430 to 0.689 under the gauged protocol, from 0.385 to 0.640 under random hold-out, and from 0.305 to 0.559 in the blocked basins. The corresponding improvements for the LSTM are 0.428 to 0.619, 0.367 to 0.546, and 0.280 to 0.450, respectively." |
| 2 | 739-741 | Must fix | "from 0.004 to 0.073 ... from 0.020 to 0.091" | "from 0.001 to 0.071 under the gauged protocol and from 0.017 to 0.094 under random hold-out" |
| 3 | 742-743 | Must fix | "larger for GNN (0.269) than for the LSTM (0.130)" | "larger for GNN (0.254) than for the LSTM (0.171)" |
| 4 | 746-747 | Must fix | "approximately 0.13-0.27" | "approximately 0.17-0.26" |
| 5 | 533-536 | Must fix | Var is computed over the 72 scored steps | "where MSE and MSLE are the mean squared error and the mean squared logarithmic error of the simulated against the NWM discharge over the 72 scored steps of each sample (8 days before and 10 days after the issue time), and Var is the variance of the NWM discharge of the reach over the training period, plus 10^-4 (m3 s-1)2 so that reaches with nearly constant discharge remain defined." |
| 6 | 536-537 | Must fix | "a training target at every reach" | "a training target at the 53,901 reaches with NWM discharge in the training period" (also lines 529-530, "at all reaches") |
| 7 | 686-688 | Must fix | "Between upstream and downstream gauges on the same river" | "Between 43 nested gauges and the largest catalog gauge upstream of each, with no other gauge in between, the median nominal travel time is 10.3 h over a median channel length of 34.3 km" (35 of the 43 pairs are on the same river stem) |
| 8 | Text S6, "Uncertainty and tests" | Must fix | "4,000 resamples and a 2.5th to 97.5th percentile interval" | "The bands of the lead curves use the same bootstrap of the mean paired difference: 10,000 resamples and a 5th to 95th percentile interval at each lead." |
| 9 | Figure S11 caption | Must fix | "NSE ... at that lead over the period shown" | "Gauges are the six with the highest GNN days 1-5 NSE in the gauged protocol. Each panel gives the NSE of the three models at that lead over the whole test period; the curves show 60 days around the largest observed discharge." |
| 10 | Figures S7, S10 captions | Must fix | class sizes sum to 22,124 without explanation | add "1,048 of the 23,172 headwater reaches are not scored because their reference discharge does not meet the scoring rule of Text S6 (most of them carry almost no flow)." |
| 11 | Figure S8 caption | Must fix | 23,172 + 22,532 + 13,131 = 58,835 | add "One headwater reach drains more than 50 km2 and is included in both (a) and (c)." |
| 12 | 345-347 | Update | "inside the upstream areas of randomly withheld gauges" | "Each reach is assigned to the gauge with the smallest basin that contains it. Forecasts for the 31,684 reaches assigned to a randomly withheld gauge come from the model of that gauge's fold ..." |
| 13 | 487-489 | Update | connectivity "is present at ... 40 of the 98" | add "At 3 of these 40 gauges, the upstream gauges report no recent discharge at any test issue, so insertion acts at 37." |
| 14 | 675-680 | Update | gain depends nonmonotonically on area; travel-time control not established | keep, and add "The gain increases with the ratio of upstream travel time to the 6 h step: it is negligible where the ratio is below 1 (-0.001 [-0.019, +0.016]) and +0.048 [+0.025, +0.076] where it is above 1. In the blocked basins the corresponding values are -0.045 [-0.094, -0.003] and +0.035 [+0.009, +0.059]." |
| 15 | 670-672 | Update | routing +0.033 | consider adding "Two gauges account for much of this mean; without them it is +0.019 [+0.009, +0.028], and the median is +0.026." |
| 16 | 680-684, 807-809 | Update | blocked-basin effect on NSE "inconclusive" | keep, and add that the average combines losses at gauges with short travel times and gains at gauges with long ones |
| 17 | 791-796 | Update | larger basins gain less because of storage and regulation; "we stratified by drainage area and not by travel time" | "Stratified by travel time, the benefit does not decrease at long travel times, so the smaller gain in the largest basins is not explained by travel time alone. Travel time and drainage area are strongly related (Spearman 0.80), and their separate effects cannot be established with these gauges." |
| 18 | 703-706 | Update | 12 h gain +0.009, negative between 24 and 60 h | keep, and add "The negative values are confined to the 14 gauges with nested visible upstream gauges (days 1-5: -0.045 [-0.064, -0.027]); at the other 26 the difference is +0.020 [+0.004, +0.041]." |
| 19 | 712-714 | Update | "This agreement does not show that travel time sets the duration of the benefit at individual gauges." | "At individual gauges, the duration of the benefit increases with the travel time from the nearest visible upstream gauge (Spearman 0.44 [0.05, 0.68], n = 37)." |
| 20 | 840-845 | Update | either effect "could contribute"; removing them "may give insertion more value" | "Counting each correction once in the trained model, without retraining, removes most of the negative differences: at the nested gauges the effect becomes +0.034 [+0.020, +0.047] at 12 h and +0.013 [+0.001, +0.024] at 24 h, and the 6 h gain is +0.065. The double counting therefore understates the value of insertion in our main results." |
| 21 | 938-941 | Update | role of travel time "is inferred rather than isolated" | "routing gains increase with travel time, but travel time and drainage area are strongly related, so the role of travel time is not isolated" |
| 22 | 943-944 | Update | "may understate" | "understate, by about 0.02 NSE at 12-60 h at nested gauges," |
| 23 | 29-30, 970-974, Key Point 3 (13-14) | Update | benefit "mainly at a 6 h lead" | true for the scheme as trained. If operator (a) is adopted or mentioned: "mainly within the first day" |

**Checked, no change needed:** lines 231-233 (reaches without a polygon), 432-436 (reference discharge), Eq. 8 and lines 465-468 (overlap described correctly), captions of Figures 3, 4, 6 and 7 (90%).

**Not available:** corrected line numbers in `main.tex` and `supplement.tex` themselves, because the files are not in the repository.

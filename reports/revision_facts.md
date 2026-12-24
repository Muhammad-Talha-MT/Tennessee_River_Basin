# Revision facts

The analysis uses saved test-period forecasts, public streamflow observations and public reach attributes. LSTM is the area-scaled LSTM and NWM is the operational forecast. No models were retrained. Each saved forecast file used in this analysis has the same 1,917 daily 00 UTC issues from 23 September 2020 to 22 December 2025. The issue filter requires GEFS and NWM forecasts and room for the full forecast horizon. The evaluation mask requires finite target observations, a finite latest observation, and a finite NWM forecast at the scored site and lead. The score calculation then uses finite forecast–observation pairs for each model. The existing study gauge sets contain 101 gauged, 98 random hold-out and 29 blocked gauges, selected by the original 24 h scoring rule. Days 1–5 means the arithmetic mean of the per-gauge values at 24, 48, 72, 96 and 120 h.

Sources for the common analysis are `scripts/revision_facts.py:20–32,168–184`, `S/v3_common.py:28–44,47–122,125–128`, `S/v3_stats.py:25–31`, `scripts/section5/s5_facts.py:102–110,121–139` and `H/evaluate.py:99–110,232,258–265,300–310,330–336,410–425`. Here `S` denotes `scripts` and `H` denotes the hydrology package. The calculation can be reproduced with `python scripts/revision_facts.py` in the study Python environment.

## 1. PBIAS

For each model, gauge and lead, PBIAS is 100 × Σ(observed − forecast) / Σ(observed) on the same pairs as NSE. Positive PBIAS denotes underprediction. The days 1–5 column takes the median across gauges after averaging the five lead-specific PBIAS values for each gauge.

| Protocol | Model | Gauges | Days 1–5 | 6 h | 240 h |
|---|---|---:|---:|---:|---:|
| Gauged | GNN | 101 | 1.98% | 0.92% | 3.96% |
| Gauged | LSTM | 101 | 7.07% | 7.38% | 0.55% |
| Gauged | NWM | 101 | 13.72% | 4.45% | 7.29% |
| Random hold-out | GNN | 98 | 6.94% | 7.70% | 7.66% |
| Random hold-out | LSTM | 98 | 8.35% | 12.09% | 3.02% |
| Random hold-out | NWM | 98 | 13.37% | 4.45% | 6.69% |
| Blocked basins | GNN | 29 | 12.15% | 18.23% | 4.14% |
| Blocked basins | LSTM | 29 | 12.65% | 10.79% | 9.21% |
| Blocked basins | NWM | 29 | 13.83% | 6.53% | 9.52% |

The direct calculation matched 100 × (1 − β) for every evaluated gauge and lead of the three models in each protocol (27,360 comparisons including protocol reuse of NWM). The largest absolute discrepancy was 7.1e-14 percentage points. The script checks the identity at an absolute tolerance of 10⁻¹⁰ percentage points. Sources are `scripts/revision_facts.py:50–65,181–184` and `S/v3_common.py:102–122,125–128`.

## 2. Paired KGE differences

Each difference is the first model's days 1–5 KGE minus the second model's KGE at the same gauge. KGE uses Pearson correlation, the standard deviation ratio and the mean ratio. The mean difference and the 90% interval use the original paired gauge bootstrap with 10,000 resamples, seed 0 and the 5th and 95th percentiles. Wilcoxon signed-rank p-values are Holm-corrected across the available Table 8 contrasts separately within each protocol. The gauged protocol has six contrasts because GNN-Instat was trained for the two hold-out protocols.

Sources are `scripts/revision_facts.py:88–112` for every row, `S/v3_common.py:102–128,212–219,233–236,250–260` for the score and statistical routines, and `scripts/section5/s5_facts.py:37,121–139,202–225` for the contrast family and original pairing. The row order is from `reports/section5/s5_3_contrasts.csv:2–25`.

| Protocol | Contrast | Pairs | Mean ΔKGE | 90% gauge interval | Holm p |
|---|---|---:|---:|---:|---:|
| Gauged | GNN − LSTM | 101 | +0.05063 | [+0.03763, +0.06325] | 8.6701e-08 |
| Gauged | GNN − NWM | 101 | +0.09816 | [+0.06613, +0.13247] | 1.2615e-06 |
| Gauged | GNN − GNN-noMP | 101 | +0.01753 | [+0.01321, +0.02209] | 3.7884e-08 |
| Gauged | GNN − GNN-noIns | 101 | -0.00194 | [-0.00407, +0.00002] | 0.58664 |
| Gauged | GNN-noIns − LSTM | 101 | +0.05257 | [+0.04023, +0.06458] | 1.3597e-08 |
| Gauged | GNN-noMP − LSTM | 101 | +0.03310 | [+0.01907, +0.04653] | 1.2126e-05 |
| Random hold-out | GNN − LSTM | 98 | +0.00924 | [-0.01740, +0.03372] | 0.14132 |
| Random hold-out | GNN − NWM | 98 | -0.01916 | [-0.05530, +0.01696] | 0.92001 |
| Random hold-out | GNN − GNN-noMP | 98 | +0.00374 | [-0.01047, +0.01780] | 0.92001 |
| Random hold-out | GNN-noIns − GNN-Instat | 98 | +0.02226 | [+0.01012, +0.03442] | 0.0047317 |
| Random hold-out | GNN − GNN-noIns | 98 | +0.00314 | [-0.00139, +0.00755] | 0.47415 |
| Random hold-out | GNN-noIns − LSTM | 98 | +0.00611 | [-0.02016, +0.03040] | 0.27278 |
| Random hold-out | GNN-noMP − LSTM | 98 | +0.00550 | [-0.01868, +0.02811] | 0.14132 |
| Random hold-out | GNN-Instat − LSTM | 98 | -0.01616 | [-0.04428, +0.01018] | 0.79525 |
| Blocked basins | GNN − LSTM | 29 | -0.03813 | [-0.07212, -0.00447] | 0.50413 |
| Blocked basins | GNN − NWM | 29 | +0.02575 | [-0.03894, +0.10225] | 0.51202 |
| Blocked basins | GNN − GNN-noMP | 29 | +0.02070 | [+0.00182, +0.04004] | 0.50413 |
| Blocked basins | GNN-noIns − GNN-Instat | 29 | +0.04453 | [+0.02400, +0.06484] | 0.0058482 |
| Blocked basins | GNN − GNN-noIns | 29 | -0.00826 | [-0.01504, -0.00123] | 0.4387 |
| Blocked basins | GNN-noIns − LSTM | 29 | -0.02987 | [-0.06388, +0.00389] | 0.51202 |
| Blocked basins | GNN-noMP − LSTM | 29 | -0.05883 | [-0.08262, -0.03581] | 0.0032638 |
| Blocked basins | GNN-Instat − LSTM | 29 | -0.07440 | [-0.10647, -0.04097] | 0.0051514 |

## 3. HUC-8 bootstrap for NSE

The gauge catalog's COMID joins each gauge to its NHDPlus v2.1 flowline. The first eight characters of the flowline's REACHCODE, including its leading zero, identify the HUC-8. Within each protocol, the bootstrap draws as many HUC-8 units as are occupied by the evaluation gauges. Each draw is with replacement. All paired gauge differences in a drawn unit enter the resampled mean, with repeat draws contributing those gauges again. This gives each gauge occurrence the same weight, so a larger unit contributes more observations. Each interval uses 10,000 draws with seed 0 and the 5th and 95th percentiles.

| Protocol | Evaluation gauges | HUC-8 units |
|---|---:|---:|
| Gauged | 101 | 31 |
| Random hold-out | 98 | 31 |
| Blocked basins | 29 | 7 |

The statistical classifications were the same for all 22 contrasts. In the revised Table 8, the blocked GNN − GNN-noIns row is labeled “Not a test” for the insertion question because those evaluation gauges have no visible gauge upstream. It is statistically inconclusive with either interval under the rule below (revised `main.tex:750,757`). As in the original analysis, Holm-adjusted paired TOST takes precedence when it establishes equivalence. The table gives the tightest passing margin. Otherwise, a contrast is different when the original Holm-adjusted Wilcoxon p is below 0.05 and the relevant 90% interval excludes zero, and inconclusive in the remaining cases. The gauge-bootstrap estimates and intervals were reproduced against the saved Table S6 values before substituting the HUC-8 interval.

Sources are `scripts/revision_facts.py:35–47,68–86,88–111,176–184` for the join, counts, intervals and classifications, `S/v3_common.py:212–219,239–260` for the gauge bootstrap and tests, and `scripts/section5/s5_facts.py:202–225` for the original NSE analysis and status rule. The existing intervals and tests appear at `reports/section5/s5_3_contrasts.csv:2–25`.

| Protocol | Contrast | 90% gauge interval | 90% HUC-8 interval | NSE Holm p | Status with either interval |
|---|---|---:|---:|---:|---|
| Gauged | GNN − LSTM | [+0.00657, +0.03466] | [+0.00312, +0.03693] | 0.053415 | Inconclusive |
| Gauged | GNN − NWM | [+0.22566, +0.39751] | [+0.23200, +0.39034] | 4.6389e-16 | Different |
| Gauged | GNN − GNN-noMP | [+0.00169, +0.00851] | [+0.00097, +0.00894] | 0.050867 | Equivalent ±0.01 |
| Gauged | GNN − GNN-noIns | [+0.00111, +0.00364] | [+0.00076, +0.00374] | 0.0031724 | Equivalent ±0.01 |
| Gauged | GNN-noIns − LSTM | [+0.00448, +0.03212] | [+0.00090, +0.03449] | 0.08182 | Inconclusive |
| Gauged | GNN-noMP − LSTM | [+0.00241, +0.02798] | [-0.00159, +0.03101] | 0.082535 | Inconclusive |
| Random hold-out | GNN − LSTM | [-0.01010, +0.03739] | [-0.01825, +0.04276] | 0.012081 | Inconclusive |
| Random hold-out | GNN − NWM | [+0.12512, +0.29769] | [+0.12520, +0.29681] | 5.4221e-10 | Different |
| Random hold-out | GNN − GNN-noMP | [-0.00170, +0.05368] | [-0.00072, +0.05411] | 0.98583 | Inconclusive |
| Random hold-out | GNN-noIns − GNN-Instat | [+0.01609, +0.05267] | [+0.01514, +0.05588] | 1.3498e-05 | Different |
| Random hold-out | GNN − GNN-noIns | [-0.00654, +0.00739] | [-0.00676, +0.00865] | 0.98583 | Equivalent ±0.02 |
| Random hold-out | GNN-noIns − LSTM | [-0.01429, +0.04004] | [-0.02490, +0.04596] | 0.012081 | Inconclusive |
| Random hold-out | GNN-noMP − LSTM | [-0.05228, +0.02661] | [-0.05923, +0.02929] | 0.014907 | Inconclusive |
| Random hold-out | GNN-Instat − LSTM | [-0.05882, +0.01565] | [-0.07343, +0.02210] | 0.27394 | Inconclusive |
| Blocked basins | GNN − LSTM | [+0.02570, +0.10514] | [-0.01850, +0.11375] | 0.089425 | Inconclusive |
| Blocked basins | GNN − NWM | [+0.18610, +0.64296] | [+0.23287, +0.64699] | 9.5427e-05 | Different |
| Blocked basins | GNN − GNN-noMP | [-0.03832, +0.01003] | [-0.05104, +0.01426] | 1 | Inconclusive |
| Blocked basins | GNN-noIns − GNN-Instat | [-0.03748, +0.02133] | [-0.05564, +0.02231] | 1 | Inconclusive |
| Blocked basins | GNN − GNN-noIns | [+0.00209, +0.02573] | [+0.00264, +0.03119] | 1 | Inconclusive |
| Blocked basins | GNN-noIns − LSTM | [+0.01527, +0.09044] | [-0.02999, +0.10165] | 0.14614 | Inconclusive |
| Blocked basins | GNN-noMP − LSTM | [+0.04211, +0.11640] | [+0.01622, +0.12063] | 0.0097911 | Different |
| Blocked basins | GNN-Instat − LSTM | [+0.02024, +0.10012] | [-0.00326, +0.10205] | 0.082953 | Inconclusive |

## 4. High-flow definitions

**Highest 5% of observed flows.** At each gauge, model and days 1–5 lead, the code takes the 95th percentile of observed flows among the valid forecast–observation pairs at that lead and retains the pairs at or above the threshold, including ties. It requires at least 100 valid pairs before thresholding. The signed statistic is 100 × (mean forecast / mean observation − 1) on the retained pairs. The ratio of means equals the ratio of sums over these equal-duration pairs, so the statistic is a relative volume bias over the selected pairs. The code averages the lead-specific ratios across the five daily leads for each gauge, then takes the median across gauges. The range extends from −37.25% for gauged GNN-noIns to −48.04% for blocked GNN-Instat. Sources are `S/v3_kge_highflow.py:20,95–111,142–144`, `scripts/section5/s5_facts.py:514–524,540–554` and `reports/section5/s5_6_highflow.csv:3,16`.

Quoted from `S/v3_kge_highflow.py:101–106,111,144`.

```python
ok = np.isfinite(o[:, lead]) & np.isfinite(f[:, lead])
oo, ff = o[ok, lead], f[ok, lead]
if len(oo) < 100:
    continue
top = oo >= np.percentile(oo, 95)
bias.append(ff[top].mean() / oo[top].mean() - 1)
```

```python
row[f"peak_bias_{label}"] = np.mean(bias) if bias else np.nan
```

```python
median_peak_bias_top5pct=float(np.nanmedian(hf[f"peak_bias_{label}"])),
```

**Peak timing within 24 h.** Each event is a complete 10-day issue window with all 40 observed and forecast six-hour values finite and an observed maximum at or above the gauge's estimated two-year flow. The threshold is the median of the pre-2019 observed six-hour annual maxima, using October–September water years with at least 70% of their training timestamps observed and requiring at least 10 eligible years. The early-peak bin is defined by the observed maximum. It permits observed peaks at 12, 18 and 24 h, because the first observed step is excluded. The overall bin rules also exclude the last observed step. The matched forecast is the maximum of the same issue's whole 6–240 h forecast, so the forecast maximum can occur after 24 h. The code takes the first occurrence of a tied maximum by `argmax`. Overlapping issue windows are eligible independently. The signed timing error is the forecast peak index minus the observed peak index, multiplied by 6 h. The reported value is the median of absolute errors within each gauge with at least three eligible issue windows, followed by the median across those gauges. Medians can fall between the six-hour steps. For GNN, LSTM and NWM respectively the values are 3, 6 and 6 h for both gauged and random hold-out and 1.5, 6 and 6 h for blocked basins. Sources are `S/v3_kge_highflow.py:64–76,81,115–126,149–154`, `scripts/section5/s5_facts.py:501–511,525–535,540–554` and `reports/section5/s5_6_highflow.csv:2,5–7,11–13,17–18`.

Quoted from `S/v3_kge_highflow.py:66–76`.

```python
train = times < pd.Timestamp("2019-01-01")
wy = (times[train] + pd.DateOffset(months=3)).year.to_numpy()
q2 = np.full(g.count, np.nan)
for gi in range(g.count):
    series = pd.Series(obs[train, gi])
    ok = series.notna()
    by = series.groupby(wy)
    good = (by.count() / by.size() >= 0.7)
    maxima = by.max()[good]
    if len(maxima) >= 10:
        q2[gi] = float(np.median(maxima))
```

Quoted from `S/v3_kge_highflow.py:81,115–125,153`.

```python
PEAK_BINS = {"peak <= 24 h": (0, 4), "peak 24-72 h": (4, 12), "peak 72-120 h": (12, 20), "peak 120-240 h": (20, 40)}
```

```python
full = np.isfinite(o).all(1) & np.isfinite(f).all(1)
if np.isfinite(q2[gi]) and full.any():
    ow, fw = o[full], f[full]
    peak_o, peak_f = ow.argmax(1), fw.argmax(1)
    flood = ow.max(1) >= q2[gi]
    for label, (lo, hi) in PEAK_BINS.items():
        sel = flood & (peak_o >= max(lo, 1)) & (peak_o < min(hi, 39))
        row[f"events_{label}"] = int(sel.sum())
        if sel.sum() >= 3:
            err = (peak_f[sel] - peak_o[sel]) * 6.0
            row[f"timing_abs_h_{label}"] = float(np.median(np.abs(err)))
```

```python
timing_median_abs_h=float(np.nanmedian(hf[c])) if c in hf and hf[c].notna().any() else np.nan,
```

## 5. Leakage check

The largest absolute forecast change under either leakage perturbation in the FP32 check was **0.0006561279296875 m³/s**. It followed perturbing future observations. The largest corresponding change in the BF16 check was **0.1533050537109375 m³/s**. The checks used trained GNN and GNN-noIns checkpoints for random hold-out fold 1 and covered 12 gauge–issue cases in each precision. The first three rows below give the maximum across every gauge output and forecast lead inspected in the check. The positive control reports the change at the target gauge when available upstream observations were hidden.

| Comparison | FP32 maximum (m³/s) | BF16 maximum (m³/s) |
|---|---:|---:|
| Perturb observations after issue time | 0.00065612793 (CSV line 2) | 0.153305054 (CSV line 5) |
| Replace withheld gauges’ true flow | 0.000480651855 (CSV line 4) | 0.103363037 (CSV line 11) |
| Rerun with identical inputs | 0.000480651855 (CSV line 4) | 0.143463135 (CSV line 2) |
| Hide visible upstream observations | 10.6890869 (CSV line 7) | 10.7141304 (CSV line 7) |

Sources are `S/v3_leak_check.py:22,30–50,52–77`, `reports/v3_tables/leak_check.csv` (FP32), `reports/v3_tables/leak_check_bf16.csv` (BF16) and `scripts/revision_facts.py:152–165`.

## 6. Six-hour averaging and annual peak flow

The calculation uses water year 2024 (1 October 2023 through 30 September 2024 UTC), the latest full October–September year in the saved CAMELS-H hourly release. All 101 gauged evaluation sites enter the calculation. The area split uses NHDPlus total drainage area at the gauge's matched reach, as in the paper's Section 5 analysis. The six-hour series uses the study's UTC bins and requires all six constituent hourly values for a bin mean. For each gauge, the reported reduction is (maximum hourly flow − maximum six-hour mean) / maximum hourly flow. The two maxima are taken over the available data in their respective annual series.

| NHDPlus drainage area | Gauges | 95th percentile | Maximum | USGS gauge at maximum |
|---|---:|---:|---:|---|
| Below 200 km² | 27 | 65.35% | 89.15% | 03450000 |
| Above 200 km² | 74 | 69.18% | 78.77% | 03479000 |

The maxima in both size groups occurred where the hourly peak's six-hour bin was incomplete. This affected 5 gauges below 200 km² and 14 above. Three gauges below 200 km² had fewer than 70% of their six-hour bins available. To isolate averaging on the same observations, restricting the hourly maximum to the hours in complete six-hour bins gives the following reductions, with all 101 gauges still represented.

| NHDPlus drainage area | 95th percentile | Maximum |
|---|---:|---:|
| Below 200 km² | 38.87% | 52.37% |
| Above 200 km² | 36.28% | 53.46% |

Sources are `scripts/revision_facts.py:17,35–47,115–149,176–187`, the `hourly_to_six_hour` function in `data/gauges.py:36–42` within the package, and `scripts/section5/s5_facts.py:75–78` for the study area definition.

## Replacement text for the paper

The line numbers below refer to the attached `main.tex` and `supplement.tex` drafts. The Table 8 block includes the original rows with both new columns filled.

### `main.tex:594` — Section 4.1 PBIAS

Replace the placeholder after “the median days 1--5 PBIAS is” with the following text. The sentence already ends in a period.

```latex
1.98\%, 7.07\%, and 13.72\% in the gauged protocol, 6.94\%, 8.35\%, and
13.37\% in the random hold-out, and 12.15\%, 12.65\%, and 13.83\% in the
blocked basins (GNN, LSTM, and NWM, respectively)
```

The peak-timing wording at `main.tex:600` can follow the event selection in Section 4 by using “For observed peaks within 24~h of issue” for the first clause.

### `main.tex:730–753` — Table 8, “HUC-8 int.” and “ΔKGE”

Replace the table body with these rows. The HUC-8 column gives the NSE interval and the ΔKGE column gives the mean paired KGE difference. The KGE intervals and their own Holm p-values appear in Section 2 above.

```latex
Gauged & GNN $-$ LSTM & 101 & +0.020 & [+0.007, +0.035] & [+0.003, +0.037] & 0.053 & +0.051 & Inconclusive \\
 & GNN $-$ NWM & 101 & +0.303 & [+0.226, +0.398] & [+0.232, +0.390] & $<$0.001 & +0.098 & Different \\
 & GNN $-$ GNN-noMP & 101 & +0.005 & [+0.002, +0.009] & [+0.001, +0.009] & 0.051 & +0.018 & Equiv. (0.01) \\
 & GNN $-$ GNN-noIns & 101 & +0.002 & [+0.001, +0.004] & [+0.001, +0.004] & 0.003 & $-$0.002 & Equiv. (0.01) \\
 & GNN-noIns $-$ LSTM & 101 & +0.017 & [+0.004, +0.032] & [+0.001, +0.034] & 0.082 & +0.053 & Inconclusive \\
 & GNN-noMP $-$ LSTM & 101 & +0.015 & [+0.002, +0.028] & [$-$0.002, +0.031] & 0.083 & +0.033 & Inconclusive \\
\addlinespace
Random hold-out & GNN $-$ LSTM & 98 & +0.015 & [$-$0.010, +0.037] & [$-$0.018, +0.043] & 0.012 & +0.009 & Inconclusive \\
 & GNN $-$ NWM & 98 & +0.207 & [+0.125, +0.298] & [+0.125, +0.297] & $<$0.001 & $-$0.019 & Different \\
 & GNN $-$ GNN-noMP & 98 & +0.023 & [$-$0.002, +0.054] & [$-$0.001, +0.054] & 0.986 & +0.004 & Inconclusive \\
 & GNN-noIns $-$ GNN-Instat & 98 & +0.033 & [+0.016, +0.053] & [+0.015, +0.056] & $<$0.001 & +0.022 & Different \\
 & GNN $-$ GNN-noIns & 98 & +0.000 & [$-$0.007, +0.007] & [$-$0.007, +0.009] & 0.986 & +0.003 & Equiv. (0.02) \\
 & GNN-noIns $-$ LSTM & 98 & +0.015 & [$-$0.014, +0.040] & [$-$0.025, +0.046] & 0.012 & +0.006 & Inconclusive \\
 & GNN-noMP $-$ LSTM & 98 & $-$0.009 & [$-$0.052, +0.027] & [$-$0.059, +0.029] & 0.015 & +0.006 & Inconclusive \\
 & GNN-Instat $-$ LSTM & 98 & $-$0.018 & [$-$0.059, +0.016] & [$-$0.073, +0.022] & 0.274 & $-$0.016 & Inconclusive \\
\addlinespace
Blocked basins & GNN $-$ LSTM & 29 & +0.066 & [+0.026, +0.105] & [$-$0.018, +0.114] & 0.089 & $-$0.038 & Inconclusive \\
 & GNN $-$ NWM & 29 & +0.390 & [+0.186, +0.643] & [+0.233, +0.647] & $<$0.001 & +0.026 & Different \\
 & GNN $-$ GNN-noMP & 29 & $-$0.013 & [$-$0.038, +0.010] & [$-$0.051, +0.014] & 1.000 & +0.021 & Inconclusive \\
 & GNN-noIns $-$ GNN-Instat & 29 & $-$0.006 & [$-$0.037, +0.021] & [$-$0.056, +0.022] & 1.000 & +0.045 & Inconclusive \\
 & GNN $-$ GNN-noIns & 29 & +0.012 & [+0.002, +0.026] & [+0.003, +0.031] & 1.000 & $-$0.008 & Not a test \\
 & GNN-noIns $-$ LSTM & 29 & +0.053 & [+0.015, +0.090] & [$-$0.030, +0.102] & 0.146 & $-$0.030 & Inconclusive \\
 & GNN-noMP $-$ LSTM & 29 & +0.079 & [+0.042, +0.116] & [+0.016, +0.121] & 0.010 & $-$0.059 & Different \\
 & GNN-Instat $-$ LSTM & 29 & +0.059 & [+0.020, +0.100] & [$-$0.003, +0.102] & 0.083 & $-$0.074 & Inconclusive \\
```

### `supplement.tex:41` — Text S1, leakage check

Replace the sentence beginning “A leakage check on the trained fold models” and its following placeholder with this text. This gives the measured changes and the identical-input comparison.

```latex
We altered the withheld gauges' true flow or the visible gauges' flow
after issue time in 12 gauge--issue cases using the trained GNN and
GNN-noIns models for the first random hold-out fold. The largest absolute
forecast change was $6.56\times10^{-4}$~m$^3$~s$^{-1}$ in single precision,
compared with $4.81\times10^{-4}$~m$^3$~s$^{-1}$ when rerunning identical
inputs. In the bfloat16 evaluation precision, the corresponding maxima
were 0.153 and 0.143~m$^3$~s$^{-1}$.
```

### `supplement.tex:193` — Text S6, spatial dependence

Replace the placeholder after “These intervals are given in Table~8 of the main text.”

```latex
We assigned gauges to HUC-8 subbasins using the first eight digits of
the NHDPlus reach code at each gauge. The gauged, random hold-out, and
blocked protocols included 31, 31, and 7 subbasins, respectively.
Using the HUC-8 intervals with the original tests changed none of the
statuses in Table~8.
```

### `supplement.tex:195` — Text S6, high-flow bias and peak timing

Replace the single placeholder after the PBIAS definition with both paragraphs.

```latex
For each model, gauge, and lead, we require at least 100 valid
forecast--observation pairs. We select the pairs whose observed flow
is at or above the 95th percentile of the observations in those pairs.
We divide the mean forecast by the mean observation over the selected
pairs, subtract one, and express the result as a percentage. We
average these percentages over the leads of 24, 48, 72, 96, and 120~h
for each gauge and then take the median across gauges.

For timing, we use complete 10-day issue windows in which the observed
maximum reaches the gauge's estimated two-year flow. We estimate that
flow as the median of annual maxima before 2019, using water years
with at least 70\% coverage and requiring at least ten such years.
We group windows by the lead of the observed maximum and exclude
observed maxima at the first and last time steps. The first group
contains observed maxima at 12, 18, and 24~h. The matched forecast
peak is the maximum over all leads from 6 to 240~h for the same issue.
We multiply the absolute difference between the two peak indices by
6~h, take the median within each gauge with at least three eligible
windows, and then take the median across those gauges.
```

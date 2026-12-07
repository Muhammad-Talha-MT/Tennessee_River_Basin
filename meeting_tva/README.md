# TVA meeting material (December 2026)

Answers the advisor's request: when TVA's forecast is better and when ours is, plans to improve, and what to ask TVA for.
Kept apart from the paper (reports/, scripts/section*): these scripts only read saved forecasts.

Order (see RUNLOG.md for the exact commands):
`scripts/tva_rain_forecasts.py` (GPU, in the repo root scripts/) -> `build_data.py` -> `analysis.py` -> `figures.py` -> `figures2.py` -> `peaks.py` ->
`reach_event.py` (GPU) -> `analysis_reach.py` -> `figures3.py` -> `build_deck.py` (needs python-pptx).
Also needed: the observed-rain GNN evaluation (scripts/m0_aorc_evaluate.sh) and the paper's saved forecasts under models/attr.

results/, figures/ and deck/ are not in git (.gitignore): they are built from TVA's data and this repository is public. Rebuild them with the scripts.

- scripts/build_data.py: aligns TVA's issued forecasts (raw/tva/TVA_headwater.zip, 00 UTC issues), TVA's forecast and observed basin rain, GEFS basin
  rain, and our saved forecasts (GNN = paper model M0; GNN never saw the gauge; LSTM; NWM; persistence; GNN with observed rain; GNN with TVA rain).
- scripts/analysis.py: tables in results/ (method notes in the docstring):
  r1 skill by lead, r2 difference to TVA by lead, r3 summary by lead window, r4 per gauge (+ r4b vs basin attributes), r5 flow classes,
  r6 threshold skill (POD/FAR/CSI at the 90th and 99th percentile), r7 flood events (peak size and timing), r8 season, r9 rain-forecast quality,
  r10 wet vs dry weather, r11 extra GNN runs (never-seen gauge, observed rain, TVA rain), r12 blend of TVA and GNN (fit 2020-2022, test 2023-2025).
- scripts/figures.py then scripts/figures2.py: figures/ (figures2 replaces f1, f2, f3, f5, f6 and adds g0-g4, f1b, p1-p3).
- scripts/reach_event.py, analysis_reach.py, figures3.py: reach level (q1-q5, h0-h6).
- scripts/peaks.py: flood peak size and timing (s1, s2, p0_peaks).
- scripts/build_deck.py: deck/TVA_meeting_Dec2026.pptx; every number on a slide is read from results/.

# TVA meeting run log (separate from the paper's RUNLOG.md)

Nothing here changes the paper's code or results: these scripts only read saved forecasts under /data/tva_data/models/attr and write to
meeting_tva/ and /data/tva_data/models/tva_meeting/.

- 2026-12-03 GPU run: the paper's GNN (M0, all-gauge model, models/attr/M0_s1/best.pt) with TVA's basin rain forecast at TVA basins, GEFS elsewhere
  (scripts/tva_rain_forecasts.py, unchanged, written for the earlier model):
  `CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --rdzv-backend c10d --rdzv-endpoint 127.0.0.1:0 --local-addr 127.0.0.1 --nproc_per_node 4 scripts/tva_rain_forecasts.py
  --out /data/tva_data/models/tva_meeting/M0_tva_rain --model /data/tva_data/models/attr/M0_s1/best.pt --gauged-only`
  log /data/tva_data/logs/tva_meeting/M0_tva_rain.log. Two failed starts before this one (--standalone rendezvous timed out on the host name;
  then CUDA_VISIBLE_DEVICES=3 left in the shell gave "invalid device ordinal"); no output from them.
- `python meeting_tva/scripts/build_data.py` -> /data/tva_data/models/tva_meeting/aligned.npz, results/stations.csv
- `python meeting_tva/scripts/analysis.py` -> results/r1-r12 CSVs (29 gauges kept of 34)
- `python meeting_tva/scripts/figures.py` -> figures/f1-f8
- `python meeting_tva/scripts/build_deck.py` (venv with python-pptx, pandas, matplotlib, pillow) -> deck/TVA_meeting_Dec2026.pptx, deck/preview/
- 2026-12-03 second deck: analysis.py extended (r13 wet/dry by lead, r14 season by lead, r15 gauge x lead, r16 KGE parts by lead, r17 measured levers);
  `python meeting_tva/scripts/figures.py && python meeting_tva/scripts/figures2.py` (figures2 replaces f1, f2, f3, f5, f6 with lead-hour versions and a
  zoom on the first 72 h; adds g0 study-area map, g1 gauge x lead heat map, f1b difference at every lead, g4 KGE parts, p1 levers, p2 plans, p3 TVA data);
  build_deck.py -> 18 slides, no presenter name or affiliation.
- 2026-12-03 reach level: `CUDA_VISIBLE_DEVICES=0 python meeting_tva/scripts/reach_event.py --issues 2021-03-26 2021-03-27` (M0 all-gauge model over all
  58,834 reaches, plus NWM forecast and retrospective) -> /data/tva_data/models/tva_meeting/reach_event.npz; `python meeting_tva/scripts/analysis_reach.py`
  -> results/q1-q5 (coverage, reach skill from the paper's every-reach evaluation, unseen gauges, nearest-gauge transfer test, March 2021 flood at every
  reach); `python meeting_tva/scripts/figures3.py` -> figures/h0-h6; build_deck.py -> 25 slides (7 reach-level slides after the blend slide).
- station slides restricted (user): only the 128 USGS catalog gauges (figures/section3/gauge_table.csv) and the 29 TVA stations used in the comparison
  (results/r4_per_gauge.csv). Changed analysis_reach.py (q1), figures3.py (h0, h1), build_deck.py (the two slides and notes); elevation colorbar on both maps
  moved to the top left so no gauge is covered (figures2.py g0, figures3.py h0). Earlier counts (188 USGS list, 37/43 TVA) are no longer shown.
  Rerun: analysis_reach.py, figures2.py, figures3.py, build_deck.py.
- peak slide (TVA is interested in peak size and timing): `python meeting_tva/scripts/peaks.py` -> results/s1_peak_events.csv, s2_peak_summary.csv,
  figures/p0_peaks.png (+/- 48 h search window; peaks 0-18, 24-42, 48-66, 72-90 h ahead); build_deck.py adds one slide after "High flows and floods"
  (26 slides). Run peaks.py before build_deck.py. The older r7 flood-event tables (+/- 36 h window) are not used on any slide of the new section.
- model slides added (settings as in paper.tex Section 4; checkpoint M0_s1 checked: 932,347 parameters, 128-unit encoder, 3 graph layers): slides 3-5
  (paper figures fig4_model and fig2_timeline copied into meeting_tva/figures as m1, m2; originals unchanged) and one backup slide with the model variants.
  30 slides. Only build_deck.py changed.

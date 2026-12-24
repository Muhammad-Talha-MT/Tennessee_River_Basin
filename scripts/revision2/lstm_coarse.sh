#!/usr/bin/env bash
# B1: the saved LSTM models with AORC rain averaged to 0.25 degree cells after the issue (method "lstm+gefs" of the output = that rain; "lstm+aorc" = native AORC,
# a check against the saved files). No training. CPU. Same command as ladder_benchmark in scripts/attribution_pipeline.sh, other rain folder.
cd "$(dirname "$0")/../.."; export PYTHONPATH=$PWD/src OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
export A=/data/tva_data/models/attr PY=/data/tva_data/conda_envs/tva_gnn/bin/python T=/data/tva_data/processed
one() {
  s=$1; extra=(); case $s in _f*) extra=(--holdout-fold "${s#_f}" --folds 5);; _b*) extra=(--holdout-fold "${s#_b}" --folds 3 --scheme blocked);; esac
  out=$A/revision2/lstm_coarse$s; [ -f "$out/forecasts.npz" ] && return
  "$PY" -W ignore -m torch.distributed.run --rdzv-backend c10d --rdzv-endpoint 127.0.0.1:0 --local-addr 127.0.0.1 --nproc_per_node 5 -m tva_flood evaluate-benchmark \
    --device cpu --preparation $T/test_preparation_2020_2025 --array-cache $T/test_preparation_2020_2025_arrays --gauges $T/gauges_public/gauges.nc \
    --gefs "$A/revision2/aorc_quarter_degree" --out "$out" --lstm "lstm=$A/ladder_L4_s1$s/best.pt" "${extra[@]}" > /data/tva_data/logs/attr/r2_lstm_coarse$s.log 2>&1
  echo "$s exit $?"
}
export -f one
printf '%s\n' "" _f1 _f2 _f3 _f4 _f5 _b1 _b2 _b3 | sed 's/^$/ALL/' | xargs -P 3 -I{} bash -c 'x={}; [ "$x" = ALL ] && x=""; one "$x"'
echo COMPLETE

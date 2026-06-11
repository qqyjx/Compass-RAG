#!/usr/bin/env bash
set -uo pipefail
cd ${COMPASS_ROOT:-$(pwd)}
export COMPASS_DATA_ROOT=${COMPASS_ROOT:-$(pwd)}/runtime
export PGHOST=127.0.0.1 PGPORT=5436 PGUSER=xyf PGDATABASE=compass
export PYTHONPATH=${COMPASS_ROOT:-$(pwd)}
export CUDA_VISIBLE_DEVICES=""
PY=${COMPASS_ROOT:-$(pwd)}/venv/bin/python
TAG="${FULLGRID_TAG:-fullgrid}"
mkdir -p runtime/logs
echo "[fullgrid] start tag=$TAG  $(date)"
total=0; ran=0; skip=0
for R in static drift multiclass; do
 for H in faiss_hnsw pgvector_hnsw; do
  for M in static_best faiss_auto cluster_oracle temporal_oracle random_pareto compass; do
   for S in 13 17 23; do
    total=$((total+1))
    OUT="$TAG/${R}__${H}__${M}__seed${S}"
    if [[ -f experiments/runs/$OUT/run.json ]]; then skip=$((skip+1)); continue; fi
    $PY -m experiments.run_compass --method "$M" --regime "$R" --dataset beir \
        --host "$H" --seed "$S" --mode gold --limit 500 --stream-len 6000 \
        --out "$OUT" >> runtime/logs/fullgrid.log 2>&1 \
        && { ran=$((ran+1)); echo "[fullgrid] ok  $OUT"; } || echo "[fullgrid] FAIL $OUT"
   done
  done
 done
done
echo "[fullgrid] DONE tag=$TAG total=$total ran=$ran skip=$skip  $(date)"
echo "$TAG" > runtime/FULLGRID_DONE

#!/usr/bin/env bash
set -uo pipefail
cd ${COMPASS_ROOT:-$(pwd)}
export COMPASS_DATA_ROOT=${COMPASS_ROOT:-$(pwd)}/runtime
export PGHOST=127.0.0.1 PGPORT=5436 PGUSER=xyf PGDATABASE=compass
export PYTHONPATH=${COMPASS_ROOT:-$(pwd)}
export CUDA_VISIBLE_DEVICES=""
PY=${COMPASS_ROOT:-$(pwd)}/venv/bin/python
TAG=valgrid_$(date +%H%M)
echo "[valgrid] start tag=$TAG"
for R in static drift growth multiclass; do
 for H in faiss_hnsw pgvector_hnsw; do
  for M in static_best temporal_oracle compass; do
   OUT="$TAG/${R}__${H}__${M}"
   if [[ -f experiments/runs/$OUT/run.json ]]; then echo "SKIP $OUT"; continue; fi
   echo "[valgrid] RUN $OUT"
   $PY -m experiments.run_compass --method "$M" --regime "$R" --dataset beir \
       --host "$H" --seed 13 --mode gold --limit 400 --stream-len 4000 \
       --out "$OUT" >> ${COMPASS_ROOT:-$(pwd)}/runtime/logs/valgrid.log 2>&1 \
       && echo "   ok $OUT" || echo "   FAIL $OUT"
  done
 done
done
echo "[valgrid] DONE tag=$TAG"
echo "$TAG" > ${COMPASS_ROOT:-$(pwd)}/runtime/VALGRID_DONE

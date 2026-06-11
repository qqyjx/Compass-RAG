#!/usr/bin/env bash
set -uo pipefail
cd ${COMPASS_ROOT:-$(pwd)}
export COMPASS_DATA_ROOT=${COMPASS_ROOT:-$(pwd)}/runtime PGHOST=127.0.0.1 PGPORT=5436 PGUSER=xyf PGDATABASE=compass
export PYTHONPATH=${COMPASS_ROOT:-$(pwd)} CUDA_VISIBLE_DEVICES=""
PY=${COMPASS_ROOT:-$(pwd)}/venv/bin/python
echo "[pareto] start $(date)"
declare -A SLOS=( [faiss_hnsw]="0.30 0.45 0.60 0.85 1.10 1.50" [pgvector_hnsw]="1.4 2.0 2.6 3.2 4.0 5.2" )
for H in faiss_hnsw pgvector_hnsw; do
 for FS in ${SLOS[$H]}; do
  for M in static_best faiss_auto; do
   OUT="pareto/${H}__${M}__fitslo${FS}"
   [[ -f experiments/runs/$OUT/run.json ]] && continue
   $PY -m experiments.run_compass --method "$M" --regime drift --dataset beir \
       --host "$H" --seed 13 --mode gold --limit 500 --stream-len 6000 \
       --fit-slo "$FS" --out "$OUT" >> runtime/logs/pareto.log 2>&1 \
       && echo "[pareto] ok $OUT" || echo "[pareto] FAIL $OUT"
  done
 done
done
echo "[pareto] DONE $(date)"; echo done > runtime/PARETO_DONE

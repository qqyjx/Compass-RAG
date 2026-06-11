#!/usr/bin/env bash
# 重跑全部 compass cell(bandit aleatoric 修复后); baseline cell 不受影响保留。
set -uo pipefail
cd ${COMPASS_ROOT:-$(pwd)}
export COMPASS_LOG_ARMS=1 COMPASS_DATA_ROOT=$PWD/runtime PGHOST=127.0.0.1 PGPORT=5436 PGUSER=xyf PGDATABASE=compass
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=""
PY=$PWD/venv/bin/python
echo "[rerun] start $(date)"
# 删旧 compass cell → fullgrid/growthgrid 脚本的 skip 逻辑会只补这些
rm -rf experiments/runs/fullgrid_main/*__compass__seed* experiments/runs/growthgrid/*__compass__seed*
for R in static drift multiclass; do for H in faiss_hnsw pgvector_hnsw; do for S in 13 17 23; do
  OUT="fullgrid_main/${R}__${H}__compass__seed${S}"
  $PY -m experiments.run_compass --method compass --regime "$R" --dataset beir --host "$H" \
     --seed "$S" --mode gold --limit 500 --stream-len 6000 --out "$OUT" \
     >> runtime/logs/rerun_compass.log 2>&1 && echo "[rerun] ok $OUT" || echo "[rerun] FAIL $OUT"
done; done; done
for H in faiss_hnsw pgvector_hnsw; do for S in 13 17 23; do
  OUT="growthgrid/growth__${H}__compass__seed${S}"
  $PY -m experiments.run_compass --method compass --regime growth --dataset beir --host "$H" \
     --seed "$S" --mode gold --limit 500 --stream-len 6000 --out "$OUT" \
     >> runtime/logs/rerun_compass.log 2>&1 && echo "[rerun] ok $OUT" || echo "[rerun] FAIL $OUT"
done; done
$PY scripts/make_paper_artifacts.py fullgrid_main growthgrid pareto > runtime/logs/artifacts2.log 2>&1
echo "[rerun] ALL DONE $(date)"; echo done > runtime/RERUN_DONE

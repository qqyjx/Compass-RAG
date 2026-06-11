#!/usr/bin/env bash
# 等主grid完成 → pareto扫描 → growthgrid → 生成论文产物 (全自动)
set -uo pipefail
cd ${COMPASS_ROOT:-$(pwd)}
export COMPASS_DATA_ROOT=${COMPASS_ROOT:-$(pwd)}/runtime PGHOST=127.0.0.1 PGPORT=5436 PGUSER=xyf PGDATABASE=compass
export PYTHONPATH=${COMPASS_ROOT:-$(pwd)} CUDA_VISIBLE_DEVICES=""
PY=${COMPASS_ROOT:-$(pwd)}/venv/bin/python
echo "[phase2] 等待主grid完成... $(date)"
while [[ ! -f runtime/FULLGRID_DONE ]]; do sleep 60; done
echo "[phase2] 主grid完成,开始 pareto $(date)"
bash scripts/pareto.sh
echo "[phase2] pareto完成,开始 growthgrid $(date)"
FULLGRID_TAG=growthgrid bash scripts/growthgrid.sh
echo "[phase2] growthgrid完成,生成产物 $(date)"
$PY scripts/make_paper_artifacts.py fullgrid_main growthgrid pareto > runtime/logs/artifacts.log 2>&1
echo "[phase2] ALL DONE $(date)" 
echo done > runtime/PHASE2_DONE

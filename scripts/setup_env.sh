#!/usr/bin/env bash
# setup_env.sh: one-time A800 environment setup for Compass (ICDE 2027-2).
#
# BANNER: real logs only. This script provisions the env; it never writes
# results/. tex is edited only on local WSL. Run once per A800 box.
#
# What it does:
#   1. creates a conda env under $HOME (or a venv fallback)
#   2. installs experiments/requirements.txt
#   3. checks PostgreSQL 16 + pgvector 0.7 are reachable
#   4. lays out the model + data dirs under ${COMPASS_ROOT:-$(pwd)}/runtime
#   5. prints the COMPASS_DATA_ROOT export line to add to your shell rc
set -euo pipefail

# ---------------------------------------------------------------- paths
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_ROOT="${COMPASS_DATA_ROOT:-${COMPASS_ROOT:-$(pwd)}/runtime}"
CONDA_PREFIX_BASE="${COMPASS_CONDA_BASE:-$HOME/miniconda3}"
ENV_NAME="${COMPASS_ENV_NAME:-compass}"
PY_VERSION="${COMPASS_PY_VERSION:-3.10}"

echo "[setup] repo:        $REPO_ROOT"
echo "[setup] work root:   $WORK_ROOT"
echo "[setup] conda base:  $CONDA_PREFIX_BASE"
echo "[setup] env name:    $ENV_NAME (python $PY_VERSION)"

# ---------------------------------------------------------------- 1. data/model layout
echo "[setup] creating work directories under $WORK_ROOT"
mkdir -p \
  "$WORK_ROOT/models/Qwen/Qwen3-8B" \
  "$WORK_ROOT/models/bge-large-en-v1.5" \
  "$WORK_ROOT/embeddings" \
  "$WORK_ROOT/datasets" \
  "$WORK_ROOT/cache" \
  "$WORK_ROOT/logs"

# ---------------------------------------------------------------- 2. conda / venv
if [[ -x "$CONDA_PREFIX_BASE/bin/conda" ]]; then
  echo "[setup] using conda at $CONDA_PREFIX_BASE"
  # shellcheck disable=SC1091
  source "$CONDA_PREFIX_BASE/etc/profile.d/conda.sh"
  if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "[setup] creating conda env '$ENV_NAME'"
    conda create -y -n "$ENV_NAME" "python=$PY_VERSION"
  else
    echo "[setup] conda env '$ENV_NAME' already exists; reusing"
  fi
  conda activate "$ENV_NAME"
else
  echo "[setup] conda not found at $CONDA_PREFIX_BASE; falling back to venv under $WORK_ROOT/venv"
  if [[ ! -d "$WORK_ROOT/venv" ]]; then
    python3 -m venv "$WORK_ROOT/venv"
  fi
  # shellcheck disable=SC1091
  source "$WORK_ROOT/venv/bin/activate"
fi

python -V

# ---------------------------------------------------------------- 3. python deps
echo "[setup] upgrading pip and installing experiments/requirements.txt"
python -m pip install --upgrade pip
python -m pip install -r "$REPO_ROOT/experiments/requirements.txt"

# faiss-gpu on A800 (requirements pins faiss-cpu as the portable default).
echo "[setup] note: for GPU FAISS on A800, optionally: pip uninstall -y faiss-cpu && pip install faiss-gpu"

# ---------------------------------------------------------------- 4. PostgreSQL 16 + pgvector 0.7 check
echo "[setup] checking PostgreSQL 16 + pgvector 0.7"
PG_OK=1
if command -v psql >/dev/null 2>&1; then
  PG_VER="$(psql --version 2>/dev/null | awk '{print $3}')"
  echo "[setup] psql client version: ${PG_VER:-unknown}"
else
  echo "[setup] WARN: psql client not on PATH"
  PG_OK=0
fi

PGHOST="${PGHOST:-127.0.0.1}"
PGPORT="${PGPORT:-5432}"
PGUSER="${PGUSER:-$(whoami)}"
PGDATABASE="${PGDATABASE:-compass}"
export PGHOST PGPORT PGUSER PGDATABASE

if [[ "$PG_OK" == "1" ]]; then
  if psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d postgres -tAc "select version();" >/dev/null 2>&1; then
    SRV_VER="$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d postgres -tAc "show server_version;" 2>/dev/null)"
    echo "[setup] connected to PostgreSQL server_version=$SRV_VER"
    case "$SRV_VER" in
      16.*) echo "[setup] PostgreSQL 16 confirmed" ;;
      *)    echo "[setup] WARN: server is $SRV_VER, brief asks for PostgreSQL 16" ;;
    esac
    psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d postgres \
      -c "create database $PGDATABASE;" 2>/dev/null || echo "[setup] database $PGDATABASE already exists"
    psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" \
      -c "create extension if not exists vector;" >/dev/null 2>&1 || true
    VEC_VER="$(psql -h "$PGHOST" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" \
      -tAc "select extversion from pg_extension where extname='vector';" 2>/dev/null)"
    echo "[setup] pgvector extversion=${VEC_VER:-MISSING}"
    case "$VEC_VER" in
      0.7*|0.8*) echo "[setup] pgvector 0.7+ confirmed" ;;
      "")        echo "[setup] WARN: pgvector not installed in $PGDATABASE; build it from github.com/pgvector/pgvector (make && make install)" ;;
      *)         echo "[setup] WARN: pgvector $VEC_VER, brief asks for 0.7" ;;
    esac
  else
    echo "[setup] WARN: could not connect to PostgreSQL at $PGHOST:$PGPORT as $PGUSER."
    echo "[setup]       start the local cluster, then re-run; pgvector_hnsw host needs it."
  fi
fi

# ---------------------------------------------------------------- 5. final export hint
echo
echo "[setup] DONE. Add this to your shell rc (or the tmux env) before any run:"
echo "    export COMPASS_DATA_ROOT=$WORK_ROOT"
echo "    export PGHOST=$PGHOST PGPORT=$PGPORT PGUSER=$PGUSER PGDATABASE=$PGDATABASE"
echo "[setup] models go under $WORK_ROOT/models ; datasets under $WORK_ROOT/datasets"
echo "[setup] reminder: never hand-edit results/; smoke never writes results/."

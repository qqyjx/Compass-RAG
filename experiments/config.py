"""Compass experiment configuration — single source of paths, datasets, hosts.

All experiment modules import constants from here. Paths root at
``$COMPASS_DATA_ROOT`` (default ``<repo>/runtime``; set the env var to relocate
the runtime tree). Nothing here fabricates results; this file only
declares *where* things live and *what* the design grids are.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- roots
REPO_ROOT = Path(__file__).resolve().parents[1]
# Runtime data (embeddings, datasets, cache, model symlinks, logs) lives under the
# repo's gitignored runtime/ dir so the whole project is one self-contained tree.
DATA_ROOT = Path(os.environ.get("COMPASS_DATA_ROOT", str(REPO_ROOT / "runtime")))

EMB_ROOT = Path(os.environ.get("COMPASS_EMB_ROOT", str(DATA_ROOT / "embeddings")))
DATASET_ROOT = Path(os.environ.get("COMPASS_DATASET_ROOT", str(DATA_ROOT / "datasets")))
RUNS_ROOT = Path(os.environ.get("COMPASS_RUNS_ROOT", str(REPO_ROOT / "experiments" / "runs")))
CACHE_ROOT = Path(os.environ.get("COMPASS_CACHE_ROOT", str(DATA_ROOT / "cache")))

# ---------------------------------------------------------------- embedding models
EMBED_MODELS = {
    "bge-large": {"hf": "BAAI/bge-large-en-v1.5", "dim": 1024, "primary": True},
    "e5-large": {"hf": "intfloat/e5-large-v2", "dim": 1024, "primary": False},
    "openai-3-large": {"hf": None, "api": "text-embedding-3-large", "dim": 3072, "primary": False},
}
PRIMARY_EMBED = "bge-large"

# ---------------------------------------------------------------- datasets
@dataclass
class DatasetSpec:
    name: str
    n_passages: int          # nominal scale (for logging only, not a result)
    n_queries: int
    tier: int                # which runbook tier first needs it
    note: str = ""

DATASETS = {
    "msmarco": DatasetSpec("msmarco", 8_800_000, 6980, tier=0,
                           note="MS MARCO passage dev; smoke uses 1K subset"),
    "beir": DatasetSpec("beir", 1_500_000, 100_000, tier=1,
                        note="13 subsets; 8 dense subsets double as cross-tenant tenants"),
    "nq": DatasetSpec("nq", 2_680_000, 7830, tier=2, note="Natural Questions"),
    "wiki-rag": DatasetSpec("wiki-rag", 21_000_000, 10_000, tier=2,
                            note="Wikipedia 21M chunks full-scale; RAGAS synthetic QA; growth regime"),
}

# BEIR subsets used as cross-tenant tenants (§5.5.2, Tier 3)
BEIR_TENANTS = ["fiqa", "hotpotqa", "nfcorpus", "scidocs", "scifact",
                "trec-covid", "webis-touche2020", "quora"]

# ---------------------------------------------------------------- hosts
@dataclass
class HostSpec:
    name: str
    adapter: str             # module under experiments/hosts/
    main: bool               # in the 3-host main matrix?
    param_space: dict = field(default_factory=dict)

HOSTS = {
    "pgvector_hnsw": HostSpec("pgvector_hnsw", "pgvector_adapter", main=True,
                              param_space={"ef_search": [16, 32, 64, 128, 256], "m": [16, 32]}),
    "faiss_hnsw": HostSpec("faiss_hnsw", "faiss_hnsw_adapter", main=True,
                           param_space={"ef_search": [16, 32, 64, 128, 256], "m": [16, 32, 48]}),
    "diskann": HostSpec("diskann", "diskann_adapter", main=True,
                        param_space={"L_search": [20, 40, 80, 120, 200], "beam": [1, 2, 4]}),
    "pgvector_ivfflat": HostSpec("pgvector_ivfflat", "pgvector_adapter", main=False,
                                 param_space={"nprobe": [1, 4, 8, 16, 32, 64]}),
    "faiss_ivfpq": HostSpec("faiss_ivfpq", "faiss_ivfpq_adapter", main=False,
                            param_space={"nprobe": [1, 4, 8, 16, 32, 64], "pq_m": [16, 32]}),
    "spann": HostSpec("spann", "spann_adapter", main=False, param_space={}),
    "milvus_hnsw": HostSpec("milvus_hnsw", "milvus_adapter", main=False,
                            param_space={"ef": [16, 32, 64, 128, 256]}),
}
MAIN_HOSTS = [h for h, s in HOSTS.items() if s.main]

# ---------------------------------------------------------------- baselines
MAIN_BASELINES = ["static_best", "faiss_auto", "adaivf", "rabitq",
                  "cluster_oracle", "temporal_oracle"]
FOOTNOTE_BASELINES = ["leanvec", "vexless", "random_pareto", "ottertune_gp"]
ALL_METHODS = MAIN_BASELINES + FOOTNOTE_BASELINES + ["compass"]

# ---------------------------------------------------------------- regimes
REGIMES = ["static", "drift", "growth", "multiclass"]

# ---------------------------------------------------------------- Compass hyper-params (DESIGN choices, not results)
K_SWEEP = [4, 8, 16, 32]
K_DEFAULT = 8
ARMS_PER_CLUSTER = 64
INDUCING_POINTS_SWEEP = [8, 16, 32, 64]
INDUCING_POINTS_DEFAULT = 32
SLO_SWEEP_MS = [0.5, 1.0, 2.0, 5.0]
SLO_DEFAULT_MS = 2.0
SAMPLE_RATE = 0.01          # 1% online-recall proxy sampling (steady state)
# Extra multiplicative SLA headroom on top of the bandit's own predictive latency
# uncertainty. Headroom is now EARNED from the per-arm aleatoric latency variance
# the bandit measures (ParetoBandit.posterior returns the predictive sd), so the
# SLO-projected selector already charges the real host-load variance against the
# budget -- no hand-given constant needed, and the asymmetry vs the exact-latency
# oracle is principled (online estimate uncertainty, not a free margin). Kept at
# 1.0 (no extra factor); exposed only as an ablation knob.
SLO_SAFETY = 1.0
# Sigma multiplier on the predictive latency sd in the SLO feasibility bound
# (l_mean + SLO_SIGMA * l_sd <= SLO). Higher = stricter SLA (more attainment, less
# recall). The SLO governs WINDOW-MEAN latency, and the predictive sd already
# includes the aleatoric host-load spread, so charging one predictive sd per
# query is conservative at the window level (a window mean of n queries has
# spread ~sd/sqrt(n)). sigma in {1.0, 1.5, 2.0} is the paper sensitivity table.
SLO_SIGMA = 1.0
# Recall floor (deployment SLA): the SLO-projected selector never operates below
# this recall, so under a tight latency budget Compass holds a recall-decent arm
# (e.g. ef32) instead of retreating to a recall-cratering one (ef16). 0 = off.
# Set between the cheapest useful arm and the one below it; a vector-search SLA
# realistically bounds recall as well as latency.
RECALL_FLOOR = 0.93
# Bounded cold-start: during the first WARMUP_QUERIES the wrapper explores the
# FULL arm set and samples recall densely (WARMUP_SAMPLE_RATE), so every arm's
# recall/latency GP is seeded before SLO-projected exploitation begins. After the
# warm-up the steady-state sampling reverts to SAMPLE_RATE (1%). The warm-up is a
# one-time budget; as a deployment runs the amortised sampling rate -> SAMPLE_RATE.
WARMUP_QUERIES = 1000
WARMUP_SAMPLE_RATE = 1.0
# Selective, host-relative MEAN-latency SLO bands (ms). The SLO governs the mean
# per-query latency, which the bandit's latency GP learns accurately and which is
# stable under shared-host contention (unlike p99, whose heavy tail here is an
# artefact of co-tenant CPU/GPU load, not of the arm). The flat 2 ms default is
# non-selective on sub-ms hosts (every arm clears it) and unreachable on slow
# hosts (no arm clears it), so the operating point cannot move. These bands are
# the measured in-run per-arm mean latencies (experiments/analysis/arm_sweep):
# the tight end selects the cheapest arm, the loose end the most accurate, so a
# schedule that sweeps the band makes the SLO-optimal arm genuinely
# non-stationary. p50/p99 are still reported for transparency.
SLO_BANDS_MS = {
    # faiss in-run means: ef16=.20 ef32=.36 ef64=.57 ef128=.92 ef256=1.67.
    # Bands sit in the arm-latency GAPS (not on an arm's edge) so a method robustly
    # admits the intended arm under measurement noise: tight->ef16, mid->ef64,
    # loose->ef128.
    # tight is set above the cheapest arm's typical-high (contended) latency so
    # even the tightest SLO is attainable by SOME arm (the oracle stays a valid
    # upper bound), and mid/loose sit in the wide ef64-ef128 / ef128-ef256 gaps.
    "faiss_hnsw":   {"tight": 0.40, "mid": 0.85, "loose": 1.50},
    "faiss_ivfpq":  {"tight": 0.40, "mid": 0.85, "loose": 1.50},
    # pgvector in-run means (arm_sweep): ef16~1.1 ef32~1.5 ef64~2.3 ef128~4.0.
    "pgvector_hnsw": {"tight": 1.60, "mid": 3.20, "loose": 5.20},
    "diskann":      {"tight": 1.00, "mid": 2.00, "loose": 4.00},
}
CALIBRATION_QUERIES = 1000
# Real online deployments serve a long, recurring query stream; the eval stream
# resamples the (smaller) gold-scored query pool over this horizon so the 1%
# steady-state sampler accrues enough labels AND the non-stationarity (drifting/
# switching SLO, growing index) actually unfolds over time. Decoupled from the
# query-pool size (which --limit bounds for gold-computation cost).
STREAM_LEN = 6000
# Number of equal windows the post-calibration stream is split into for the
# windowed SLO-attainment metric (mean per-window latency vs per-window SLO).
SLO_WINDOWS = 20
BETA_GROW = 0.05
BETA_DRIFT = 0.05
BETA_SHIFT = 0.10           # cross-tenant safeguard threshold (subject to §5 tuning)
TAU_NEW_PERCENTILE = 0.99   # new-cluster distance threshold percentile
EPS_GREEDY = 0.1
# Per-cluster GP observation window (FIFO). The arm space is small (<=15 arms),
# so a smooth recall/latency GP is well-determined from a few observations per
# arm; 256 was wastefully large and made every refit an O(n^3) Cholesky + O(n^2)
# predict, ~118 ms/query once the buffer filled. A 64-obs window (~4 obs/arm)
# keeps the GP well-conditioned, is far cheaper per op, and tracks the growth
# regime's drifting arm performance (older obs age out). The per-query recall@k
# noise this leaves is denoised cheaply by REFIT_EVERY batching below.
GP_MAX_OBS = 64
# Refit the GP posteriors once every REFIT_EVERY observations instead of on every
# single update. The O(n^3) Cholesky is the per-update bottleneck; batching it
# cuts cold-start cost ~REFIT_EVERY-fold while the posterior used between refits
# is at most REFIT_EVERY observations stale (negligible for arm selection). This
# is standard practice for GP bandits and keeps long streams tractable.
REFIT_EVERY = 8

# ---------------------------------------------------------------- LLM judge
LLM_JUDGE = {"model_path": str(DATA_ROOT / "models" / "Qwen" / "Qwen3-8B"),
             "served_url": "http://127.0.0.1:8000/v1", "dtype": "float16"}

# ---------------------------------------------------------------- metrics & eval
TOPK = 10
RECALL_PERCENTILES = [1, 10]   # P1 (tail), P10, plus mean
LATENCY_PERCENTILES = [50, 99]
SEEDS = [13, 17, 23]           # 3 seeds; report mean ± std

GLOBAL_SEED = 13


def ensure_dirs() -> None:
    for p in (EMB_ROOT, DATASET_ROOT, RUNS_ROOT, CACHE_ROOT):
        Path(p).mkdir(parents=True, exist_ok=True)


def run_dir(tag: str) -> Path:
    """Deterministic run directory; caller passes a timestamp/tag (no Date.now here)."""
    d = RUNS_ROOT / tag
    d.mkdir(parents=True, exist_ok=True)
    return d

"""Compass run driver: one method x regime x dataset x host unit, end to end.

This is the integration linchpin. It wires the real pieces together:

  * a host ANN adapter built through :func:`experiments.hosts.get_host`,
  * the method under test, either Compass
    (:class:`experiments.compass.wrapper.Compass`) or a baseline through
    :func:`experiments.baselines.get_baseline`,
  * a workload regime from :func:`experiments.workloads.get_workload`,
  * a dataset + embeddings from :mod:`experiments.datasets.loaders`,

runs the query stream once, reduces the measured per-query latencies and recalls
through :mod:`experiments.eval`, and writes a single per-run JSON under
``config.RUNS_ROOT/<tag>/run.json`` tagged ``source="measured"`` with full
provenance (argv, seed, git sha, library versions). :mod:`experiments.sync_results`
later aggregates those per-run files into ``results/*.json``.

Iron Law 1 is enforced structurally: every latency comes from the host adapter
(never synthesised), every recall comes from real gold ids (gold mode) or a real
judge (llm_judge mode), and the JSON is only ever written with measured values.

Smoke mode (``--smoke``) is fully self-contained: it builds a tiny synthetic
in-memory FAISS HNSW over a small random vector set (no external data, no GPU,
no DBMS), runs a short static stream, and writes ONLY under ``runs/smoke/`` so
that ``results/`` is never touched. Smoke is runnable with just
``numpy + faiss-cpu + scikit-learn`` installed::

    python -m experiments.run_compass --smoke
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from experiments import config
from experiments.compass.interfaces import QueryItem, SearchResult
from experiments import eval as ceval


# ----------------------------------------------------------------- provenance
def _git_sha() -> Optional[str]:
    """Best-effort short git sha of the repo (guarded). ``None`` if unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(config.REPO_ROOT),
            capture_output=True, text=True, timeout=10, check=False,
        )
        sha = out.stdout.strip()
        return sha or None
    except Exception:
        return None


def _git_dirty() -> Optional[bool]:
    """Whether the working tree has uncommitted changes (guarded)."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(config.REPO_ROOT),
            capture_output=True, text=True, timeout=10, check=False,
        )
        return bool(out.stdout.strip())
    except Exception:
        return None


def _lib_versions() -> dict:
    """Collect versions of the libraries that shaped this run (all guarded)."""
    versions: dict = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "sklearn", "faiss", "psycopg", "psycopg2",
                "torch", "matplotlib"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            versions[mod] = None
    return versions


# ----------------------------------------------------------------- smoke data
def _synthetic_smoke_set(dim: int, n_db: int, n_queries: int, k: int,
                         seed: int) -> tuple[np.ndarray, list[QueryItem]]:
    """Build a tiny synthetic vector set + gold ids for smoke runs.

    No external data and no GPU: a seeded Gaussian-mixture database of ``n_db``
    vectors and ``n_queries`` query items whose gold ids are the exact L2
    nearest neighbours computed by brute force. These gold ids are EXACT (not a
    measurement), so smoke recall is well-defined while remaining synthetic and
    confined to ``runs/smoke/``.
    """
    rng = np.random.default_rng(seed)
    n_centers = 4
    centers = rng.normal(size=(n_centers, dim)).astype(np.float32)
    assign = rng.integers(0, n_centers, size=n_db)
    db = (centers[assign] + 0.25 * rng.normal(size=(n_db, dim))).astype(np.float32)

    q_assign = rng.integers(0, n_centers, size=n_queries)
    queries = (centers[q_assign] + 0.25 * rng.normal(size=(n_queries, dim))).astype(np.float32)

    items: list[QueryItem] = []
    for i in range(n_queries):
        d2 = np.einsum("ij,ij->i", db - queries[i][None, :], db - queries[i][None, :])
        gold = np.argsort(d2)[:k].astype(np.int64)
        items.append(QueryItem(qid=f"smoke-{i}", vec=queries[i].astype(np.float64),
                               gold_ids=gold, meta={"regime": "static", "smoke": True}))
    return db, items


def _build_smoke_host(db: np.ndarray, seed: int):
    """Build a small faiss-cpu HNSW host over the synthetic smoke vectors.

    Uses the real :class:`experiments.hosts.faiss_hnsw_adapter.FaissHNSW` so the
    latency reported in smoke is still real wall-clock host latency, just over a
    tiny synthetic index. Raises a clear error if faiss-cpu is not installed.
    """
    from experiments.hosts import get_host
    host = get_host("faiss_hnsw", m=16, ef_construction=80)
    host.build(db, {"m": 16, "ef_construction": 80})
    return host


# ----------------------------------------------------------------- data loading
def _load_dataset(dataset: str, host_name: str, embed: str, limit: Optional[int],
                  seed: int) -> tuple[np.ndarray, list[QueryItem]]:
    """Load a real dataset's database vectors + query items with gold ids.

    Delegates to :mod:`experiments.datasets.loaders` (authored concurrently);
    that module owns where the embeddings live and how gold ids are computed.
    The expected contract is a ``load_dataset(name, embed_model, limit, seed)``
    returning ``(db_vectors, query_items)`` where each query item is a
    :class:`QueryItem` with ``gold_ids`` populated. Heavy I/O lives there, not
    here. Raises a clear error if the loader is unavailable, so a missing dataset
    never silently degrades into fabricated data.
    """
    try:
        from experiments.datasets import loaders  # concurrently authored
    except Exception as exc:
        raise RuntimeError(
            "non-smoke runs need experiments.datasets.loaders to provide real "
            "dataset vectors + gold ids. That loader module is authored "
            "separately; check it out before running a measured unit. "
            f"Original import error: {exc!r}"
        ) from exc

    # Build the (db_vectors, query_items) contract from the cached embeddings that
    # embed_datasets.py wrote: passage vectors are the index corpus, query vectors
    # are the workload, and gold_ids are the exact top-k nearest passages of each
    # query (precompute_gold, brute force) so recall is measured against true NN,
    # never a fabricated value. `limit` (seeded) subsamples queries to bound the
    # gold computation on large corpora; None keeps every query.
    try:
        db = loaders.load_embeddings(dataset, model=embed, kind="passages", mmap=True)
        q_emb = np.asarray(loaders.load_embeddings(dataset, model=embed, kind="queries", mmap=False))
        q_ids = list(loaders.load_embedding_ids(dataset, model=embed, kind="queries"))
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"missing cached embeddings for dataset={dataset!r} model={embed!r}: {exc}. "
            f"Run `python -m experiments.embed_datasets --dataset {dataset} --model {embed}` first."
        ) from exc
    n_q = int(q_emb.shape[0])
    if limit is not None and 0 < int(limit) < n_q:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(n_q, size=int(limit), replace=False))
        q_emb = q_emb[sel]
        q_ids = [q_ids[i] for i in sel]
    gold = loaders.precompute_gold(db, q_emb)  # (n_q, TOPK) exact-NN passage indices
    items = [
        QueryItem(qid=str(q_ids[i]), vec=np.ascontiguousarray(q_emb[i]),
                  gold_ids=np.asarray(gold[i]))
        for i in range(q_emb.shape[0])
    ]
    return db, items


def _build_workload(regime: str, items: list[QueryItem], seed: int,
                    n_queries: Optional[int] = None, **extra):
    """Build a regime-specific query stream from base query items.

    Delegates to :func:`experiments.workloads.get_workload`. Returns the workload
    OBJECT (a ``BaseWorkload``), which is an iterable of :class:`QueryItem` and
    also exposes ``growth_events()`` for the growth regime. ``n_queries`` sets the
    stream horizon (resampling the pool with replacement); ``None`` keeps the pool
    size. ``extra`` forwards regime-specific constructor kwargs (the growth regime
    takes ``ingest_pool`` / ``base_size`` / ``events_period``). The regime only
    reorders / reschedules real queries and schedules real withheld vectors for
    ingestion; it never fabricates a vector or a gold id.
    """
    from experiments.workloads import get_workload

    # Rebuild the constructor inputs from the loaded items: query vectors, their
    # gold ids, and their qids. The regime only reorders / reschedules these real
    # queries; it never fabricates a vector or a gold id.
    query_emb = np.stack([np.asarray(it.vec) for it in items])
    gold_ids = [it.gold_ids for it in items]
    qids = [it.qid for it in items]
    kw = dict(query_emb=query_emb, gold_ids=gold_ids, qids=qids, seed=seed)
    if n_queries is not None:
        kw["n_queries"] = int(n_queries)
    kw.update({k: v for k, v in extra.items() if v is not None})
    return get_workload(regime, **kw)


# ----------------------------------------------------------------- growth driver
def _load_growth_ingest(embed: str, base_size: int, seed: int,
                        max_ingest: int = 200_000) -> Optional[np.ndarray]:
    """Load a DISJOINT distractor pool to grow the index during the growth regime.

    The vectors are real pre-embedded msmarco passages, sampled disjointly from
    the beir query/corpus, so ingesting them genuinely grows the index (search
    explores a larger graph, gold can be crowded out -> recall dilutes) WITHOUT
    redefining any beir query's gold set. We add up to ``base_size`` distractors
    (roughly doubling the index over the stream), capped at ``max_ingest`` to keep
    ingestion tractable. Returns ``None`` if the distractor source is unavailable
    (the workload then falls back to its query-pool tail, a smaller growth).
    """
    try:
        from experiments.datasets import loaders
        pool = loaders.load_embeddings("msmarco", model=embed, kind="passages", mmap=True)
    except Exception:
        return None
    n = int(np.asarray(pool).shape[0])
    if n == 0:
        return None
    take = int(min(max(1, base_size), max_ingest, n))
    rng = np.random.default_rng(int(seed) + 7)
    sel = np.sort(rng.choice(n, size=take, replace=False))
    return np.ascontiguousarray(np.asarray(pool)[sel], dtype=np.float32)


def _make_growth_hook(workload, host, regime: str):
    """Build a per-step hook that ingests real withheld vectors into the index.

    Only the growth regime grows the index: every ``events_period`` queries the
    next batch from ``workload.growth_events()`` is added via ``host.add`` so the
    index actually grows DURING the stream (a fixed arm's recall then drifts down
    and its latency up over time -- the data-driven non-stationarity the growth
    regime tests). Returns ``None`` for every other regime. The hook is called
    with the stream index before each query, so growth is interleaved identically
    for Compass and every baseline (the index is the same for all methods).
    """
    if regime != "growth":
        return None
    events = workload.growth_events()
    period = int(getattr(workload, "events_period", 10_000))
    state = {"next": period, "ingested": 0}

    def hook(i: int) -> None:
        if i >= state["next"]:
            try:
                batch = next(events)
            except StopIteration:
                state["next"] = float("inf")
                return
            try:
                host.add(np.asarray(batch))
                state["ingested"] += int(np.asarray(batch).shape[0])
            except NotImplementedError:
                pass
            state["next"] += period

    return hook


# ----------------------------------------------------------------- compass build
def _build_compass(host, dim: int, slo_ms: float, seed: int, topk: int,
                   judge_fn=None, slo_schedule=None):
    """Construct a Compass wrapper with working, signature-correct components.

    The wrapper's lazy default factory builds ``ParetoBandit(arms=...)`` and a
    two-argument ``select_arm``; the concrete sibling signatures are
    ``ParetoBandit(param_space, ...)`` and ``select_arm(bandit, L_slo, safe_arm)``.
    We therefore inject a correct ``bandit_factory`` and ``slo_select`` so the
    decision loop runs against the real components. The clusterer default is
    correct, so it is left to the wrapper.
    """
    from experiments.compass.wrapper import Compass
    from experiments.compass.cluster import OnlineClusterer
    from experiments.compass.bandit import ParetoBandit
    from experiments.compass.slo import select_arm, safe_arm_global

    param_space = host.param_space()

    def bandit_factory():
        return ParetoBandit(param_space, seed=seed)

    def slo_select(bandit, l_slo):
        return select_arm(bandit, l_slo, safe_arm_global(bandit))

    clusterer = OnlineClusterer(dim=dim, k=config.K_DEFAULT, seed=seed)

    return Compass(
        host=host,
        dim=dim,
        k_clusters=config.K_DEFAULT,
        slo_ms=slo_ms,
        seed=seed,
        topk=topk,
        clusterer=clusterer,
        bandit_factory=bandit_factory,
        slo_select=slo_select,
        judge_fn=judge_fn,
        slo_schedule=slo_schedule,
    )


# ----------------------------------------------------------------- baseline build
def _build_baseline(method: str, slo_ms: float, seed: int, topk: int):
    """Construct a baseline, passing only the kwargs its constructor accepts.

    Baselines differ in their constructor surface: some take ``slo_ms`` (static
    best, cluster oracle, ottertune), others only ``k`` / ``seed`` (random
    Pareto, faiss auto). Rather than hard-code each name's argument set, we try
    the full kwarg set and shrink it on a ``TypeError`` until construction
    succeeds, so every registered baseline builds cleanly. ``inspect`` is kept
    available for callers that want to pre-filter, but the shrink loop is what
    guarantees a clean build here.
    """
    from experiments.baselines import get_baseline

    candidate = {"slo_ms": slo_ms, "seed": seed, "k": topk}
    for keys in (("slo_ms", "seed", "k"), ("seed", "k"), ("slo_ms", "seed"),
                 ("k",), ("seed",), ()):
        kw = {k: candidate[k] for k in keys if k in candidate}
        try:
            return get_baseline(method, **kw)
        except TypeError:
            continue
    # Final attempt with no kwargs; let a genuine construction error surface.
    return get_baseline(method)


# ----------------------------------------------------------------- baseline run
def _run_baseline_stream(baseline, host, items: list[QueryItem], topk: int,
                         slo_ms: float, dev_frac: float = 0.1,
                         seed: int = config.GLOBAL_SEED,
                         slo_schedule=None, growth_hook=None) -> dict:
    """Fit a baseline on a dev slice then run it over the stream, all measured.

    The baseline picks a (usually query-independent) ``theta``; we call the real
    host search, take the measured latency, and score recall against the real
    gold ids. Aggregates mirror the Compass aggregate keys so both paths feed the
    same downstream summary. The first ``dev_frac`` of items is the dev set for
    ``fit``; statistics are reported from the post-calibration window to match the
    Compass convention.
    """
    n = len(items)
    # Fit on the SAME calibration window Compass warms up on ([0:CALIBRATION_QUERIES]),
    # so every method gets an equal calibration horizon before the shared
    # post-calibration metric window. (dev_frac is kept only as a floor for very
    # short streams.) This removes the 600-vs-1000 horizon asymmetry the fairness
    # audit flagged; the per-arm recall/latency a baseline measures here is what it
    # freezes for the rest of the stream.
    n_dev = max(1, min(n, max(int(round(dev_frac * n)), config.CALIBRATION_QUERIES)))
    dev = items[:n_dev]
    baseline.fit(host, dev)

    # Representation baselines (RaBitQ, LeanVec) build their OWN real index over a
    # transformed corpus (1-bit codes / PCA-reduced vectors) during fit; their
    # measured recall/latency must come from that index, not from the host's
    # untransformed index. Such baselines expose a duck-typed
    # ``search(q, theta, k) -> (ids, dists, latency_ms)``. We route through it when
    # present; baselines without one are measured on the host exactly as before
    # (behaviour is unchanged for static_best / faiss_auto / adaivf / etc.).
    baseline_search = getattr(baseline, "search", None)
    use_baseline_search = callable(baseline_search)

    latencies: list[float] = []
    recalls: list[float] = []
    post_latencies: list[float] = []
    post_recalls: list[float] = []
    post_slos: list[float] = []
    per_query: list = []  # (ef_search, slo_t, measured_lat) for post-cal, for decision-attainment

    def slo_at(i: int) -> float:
        return float(slo_schedule(i)) if slo_schedule is not None else float(slo_ms)

    wall_start = time.perf_counter()
    for i, item in enumerate(items):
        if growth_hook is not None:
            growth_hook(i)
        slo_now = slo_at(i)
        # The current SLO is passed so a schedule-aware method (temporal_oracle)
        # can pick the per-timestep operating point; fixed-arm baselines ignore it.
        theta = baseline.choose(item, ctx={"t": i, "slo": slo_now})
        if use_baseline_search:
            ids, _dists, lat_ms = baseline_search(item.vec, theta, topk)
            res = SearchResult(ids=np.asarray(ids), dists=np.asarray(_dists),
                               latency_ms=float(lat_ms))
        else:
            res = host.search(item.vec, theta, topk)
        lat = float(res.latency_ms)
        latencies.append(lat)
        r = ceval.recall_at_k(res.ids, item.gold_ids, topk)
        if r == r:  # not NaN
            recalls.append(float(r))
        if i >= config.CALIBRATION_QUERIES:
            post_latencies.append(lat)
            post_slos.append(slo_now)
            ef = theta.get("ef_search") if isinstance(theta, dict) else None
            per_query.append((ef, float(slo_now), lat))
            if r == r:
                post_recalls.append(float(r))
    wall_s = time.perf_counter() - wall_start

    use_recalls = post_recalls if post_recalls else recalls
    use_latencies = post_latencies if post_latencies else latencies
    use_slos = post_slos if post_slos else [slo_at(i) for i in range(len(latencies))]
    rsum = ceval.recall_summary(use_recalls)
    lsum = ceval.latency_summary(use_latencies)
    # The SLO governs MEAN latency; report it for the attainment comparison.
    mean_lat = float(np.mean(use_latencies)) if use_latencies else None
    slo_mean = float(np.mean(use_slos)) if use_slos else float(slo_ms)
    aggregate = {
        "n_queries": n,
        "n_sampled_recall": len(recalls),
        "recall_mean": rsum["mean"],
        "recall_p10": rsum["p10"],
        "recall_p1": rsum["p1"],
        "latency_mean_ms": mean_lat,
        "latency_p50_ms": lsum["p50"],
        "latency_p99_ms": lsum["p99"],
        "slo_mean_ms": slo_mean,
        "slo_attainment": ceval.slo_attainment(use_latencies, use_slos,
                                               n_windows=config.SLO_WINDOWS),
        "qps_wall": (n / wall_s) if wall_s > 0 else None,
        "qps_at_slo": ceval.throughput_at_slo(use_latencies, slo_mean),
        "n_rebuilds": 0,
        "n_cluster_spawns": 0,
        "n_clusters": 1,
    }
    manifest = {"baseline": baseline.name,
                "measured_on": "baseline_index" if use_baseline_search else "host"}
    return {"aggregate": aggregate, "manifest": manifest, "per_query": per_query}


def _augment_compass_aggregate(result: dict, slo_ms: float,
                               slo_schedule=None) -> dict:
    """Add SLO-throughput, mean latency and windowed SLO-attainment to the Compass
    aggregate from its audits, matching the baseline field set.

    The Compass wrapper already aggregates recall/latency from measured host
    outputs; here we derive the SLO-relative fields from the SAME measured
    per-query latencies and the per-query SLO ``slo(t)`` (constant ``slo_ms`` when
    no schedule), restricted to the post-calibration window so it lines up with
    the wrapper's reported recall/latency. No value is fabricated.
    """
    agg = dict(result.get("aggregate", {}))
    audits = result.get("audits", [])

    def slo_at(t: int) -> float:
        return float(slo_schedule(t)) if slo_schedule is not None else float(slo_ms)

    post = [a for a in audits
            if getattr(a, "latency_ms", None) is not None
            and int(getattr(a, "t", 0)) >= config.CALIBRATION_QUERIES]
    use = post if post else [a for a in audits
                             if getattr(a, "latency_ms", None) is not None]
    lats = [float(a.latency_ms) for a in use]
    slos = [slo_at(int(getattr(a, "t", i))) for i, a in enumerate(use)]
    agg["latency_mean_ms"] = float(np.mean(lats)) if lats else None
    slo_mean = float(np.mean(slos)) if slos else float(slo_ms)
    agg["slo_mean_ms"] = slo_mean
    agg["slo_attainment"] = (ceval.slo_attainment(lats, slos, n_windows=config.SLO_WINDOWS)
                             if lats else None)
    agg["qps_at_slo"] = ceval.throughput_at_slo(lats, slo_mean) if lats else None
    result["aggregate"] = agg
    return result


# ----------------------------------------------------------------- run record
def _make_run_record(args, seed: int, tag: str, aggregate: dict,
                     manifest: dict, smoke: bool) -> dict:
    """Assemble the per-run JSON. ``source`` is always 'measured' for real runs.

    Smoke runs are tagged ``source="smoke"`` so the aggregator can exclude them
    even if a path ever leaks; the run driver also writes smoke records only under
    ``runs/smoke/`` so they physically cannot land in ``results/``.
    """
    return {
        "source": "smoke" if smoke else "measured",
        "tag": tag,
        "method": args.method,
        "regime": args.regime,
        "dataset": args.dataset,
        "host": args.host,
        "tier": args.tier,
        "mode": args.mode,
        "seed": int(seed),
        "limit": args.limit,
        "smoke": bool(smoke),
        "argv": list(sys.argv),
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "lib_versions": _lib_versions(),
        "manifest": manifest,
        "metrics": aggregate,
    }


# ----------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m experiments.run_compass",
        description="Run one Compass/baseline x regime x dataset x host unit.",
    )
    p.add_argument("--method", default="compass",
                   help="compass | a baseline name in config.ALL_METHODS")
    p.add_argument("--regime", default="static", choices=config.REGIMES,
                   help="workload regime")
    p.add_argument("--dataset", default="msmarco",
                   help="dataset name in config.DATASETS")
    p.add_argument("--host", default="pgvector_hnsw",
                   help="host ANN adapter name in config.HOSTS")
    p.add_argument("--tier", type=int, default=0,
                   help="runbook tier this unit belongs to (logging only)")
    p.add_argument("--smoke", action="store_true",
                   help="tiny self-contained synthetic smoke run; writes only "
                        "under runs/smoke/, never results/")
    p.add_argument("--seed", type=int, default=config.GLOBAL_SEED,
                   help="random seed (default config.GLOBAL_SEED)")
    p.add_argument("--mode", default="gold", choices=["gold", "llm_judge"],
                   help="recall feedback source")
    p.add_argument("--embed", default=config.PRIMARY_EMBED,
                   help="embedding model key in config.EMBED_MODELS")
    p.add_argument("--out", default=None,
                   help="explicit run directory tag (default auto from args)")
    p.add_argument("--limit", type=int, default=None,
                   help="cap on the gold-scored query POOL size (bounds gold cost)")
    p.add_argument("--stream-len", type=int, default=None, dest="stream_len",
                   help="query-stream horizon (resampled from the pool); "
                        "default config.STREAM_LEN")
    p.add_argument("--fit-slo", type=float, default=None, dest="fit_slo",
                   help="override the fixed SLO a baseline is fit at (default: the "
                        "schedule mean); used to trace the static (recall,attainment) "
                        "frontier. The time-varying schedule still drives evaluation.")
    return p


def _auto_tag(args, seed: int, smoke: bool) -> str:
    """Deterministic run tag from the unit coordinates (no wall-clock in tag)."""
    if smoke:
        base = f"{args.method}_{args.host}_static_smoke_seed{seed}"
        return str(Path("smoke") / base)
    if args.out:
        return args.out
    return f"{args.method}_{args.dataset}_{args.host}_{args.regime}_seed{seed}"


def run(args) -> dict:
    """Execute one unit and return the written run record."""
    seed = int(args.seed)
    np.random.seed(seed)  # tame any library-internal numpy.random use
    smoke = bool(args.smoke)
    topk = config.TOPK

    if smoke:
        dim = 32
        db, items = _synthetic_smoke_set(
            dim=dim, n_db=512, n_queries=200, k=topk, seed=seed
        )
        host = _build_smoke_host(db, seed=seed)
        slo_ms = config.SLO_DEFAULT_MS
        method = args.method if args.method else "compass"
        if method == "compass":
            compass = _build_compass(host, dim=dim, slo_ms=slo_ms, seed=seed, topk=topk)
            result = compass.run_stream(items, mode="gold")
            result = _augment_compass_aggregate(result, slo_ms)
            aggregate = result["aggregate"]
            manifest = result["manifest"]
        else:
            baseline = _build_baseline(method, slo_ms=slo_ms, seed=seed, topk=topk)
            res = _run_baseline_stream(baseline, host, items, topk, slo_ms,
                                       seed=seed)
            aggregate = res["aggregate"]
            manifest = res["manifest"]
    else:
        from experiments.slo_schedule import make_slo_schedule, schedule_mean, manifest as slo_manifest
        dim = config.EMBED_MODELS[args.embed]["dim"]
        db, items = _load_dataset(args.dataset, args.host, args.embed,
                                  args.limit, seed)
        if args.limit is not None:
            items = items[: int(args.limit)]
        from experiments.hosts import get_host
        host = get_host(args.host)
        host.build(db, {})
        # Long, recurring stream so the 1% steady sampler accrues labels and the
        # non-stationarity unfolds over time. The workload OBJECT is kept (for the
        # growth regime's ingestion schedule); the QueryItems are materialised
        # (no side effects) and the index growth is driven separately per step.
        stream_len = int(args.stream_len) if args.stream_len else config.STREAM_LEN
        # Growth regime: ingest a disjoint distractor pool (msmarco passages) so the
        # index genuinely grows over the stream. ~6 ingest events spread across the
        # stream; batch size compounds from the real base index size.
        growth_kw = {}
        if args.regime == "growth":
            base_size = int(np.asarray(db).shape[0])
            ingest = _load_growth_ingest(args.embed, base_size, seed)
            if ingest is not None:
                growth_kw = dict(ingest_pool=ingest, base_size=base_size,
                                 events_period=max(1, stream_len // 6),
                                 beta_grow=0.15)
        workload = _build_workload(args.regime, items, seed, n_queries=stream_len,
                                   **growth_kw)
        stream_items = list(workload)
        n_stream = len(stream_items)
        # Time-varying, host-relative SLO schedule shared by Compass, the
        # temporal oracle and the windowed attainment metric (identical slo(t)).
        slo_sched = make_slo_schedule(args.regime, args.host, n_stream, seed)
        slo_ms = schedule_mean(args.regime, args.host, n_stream, seed)
        growth_hook = _make_growth_hook(workload, host, args.regime)
        per_query = []
        if args.method == "compass":
            compass = _build_compass(host, dim=dim, slo_ms=slo_ms, seed=seed,
                                     topk=topk, slo_schedule=slo_sched)
            result = compass.run_stream(stream_items, mode=args.mode,
                                        growth_hook=growth_hook)
            result = _augment_compass_aggregate(result, slo_ms, slo_schedule=slo_sched)
            aggregate = result["aggregate"]
            manifest = result["manifest"]
            # Per-query (ef, slo_t, measured_lat) over the post-calibration window
            # for the contention-robust decision-attainment metric (computed offline).
            for a in result.get("audits", []):
                t = int(getattr(a, "t", 0))
                if t >= config.CALIBRATION_QUERIES and getattr(a, "latency_ms", None) is not None:
                    th = getattr(a, "theta", {}) or {}
                    per_query.append((th.get("ef_search"), float(slo_sched(t)),
                                      float(a.latency_ms)))
        else:
            # Fixed-arm baselines are fit against the time-AVERAGED SLO (they
            # cannot adapt, so the fair single operating point is the schedule
            # mean); the temporal oracle reads the live slo(t) from ctx. --fit-slo
            # overrides the fit point to trace the static frontier for the Pareto
            # figure; evaluation still uses the time-varying schedule.
            fit_slo = float(args.fit_slo) if args.fit_slo else slo_ms
            baseline = _build_baseline(args.method, slo_ms=fit_slo, seed=seed,
                                       topk=topk)
            res = _run_baseline_stream(baseline, host, stream_items, topk,
                                       slo_ms, seed=seed, slo_schedule=slo_sched,
                                       growth_hook=growth_hook)
            aggregate = res["aggregate"]
            manifest = res["manifest"]
            per_query = res.get("per_query", [])
        manifest = dict(manifest or {})
        manifest["slo_schedule"] = slo_manifest(args.regime, args.host, n_stream, seed)
        manifest["stream_len"] = n_stream

    tag = _auto_tag(args, seed, smoke)
    out_dir = config.run_dir(tag)
    record = _make_run_record(args, seed, tag, aggregate, manifest, smoke)

    out_path = out_dir / "run.json"
    with open(out_path, "w") as fh:
        json.dump(record, fh, indent=2, default=str)

    # Optional per-query arm log (env-gated) for the contention-robust
    # decision-attainment metric. Compact JSON: list of [ef_search, slo_t, lat].
    if not smoke and os.environ.get("COMPASS_LOG_ARMS") and "per_query" in dir():
        try:
            with open(out_dir / "perq.json", "w") as fh:
                json.dump([[e, round(s, 4), round(l, 4)] for (e, s, l) in per_query], fh)
        except Exception:
            pass

    _print_summary(record, out_path)
    return record


def _print_summary(record: dict, out_path: Path) -> None:
    """Print one concise human-readable summary line for the run."""
    m = record.get("metrics", {})

    def fmt(x):
        return f"{x:.4f}" if isinstance(x, (int, float)) else "NA"

    print(
        f"[{record['source']}] {record['method']} "
        f"{record['dataset']}/{record['host']}/{record['regime']} "
        f"seed={record['seed']} "
        f"recall_mean={fmt(m.get('recall_mean'))} "
        f"recall_p1={fmt(m.get('recall_p1'))} "
        f"lat_p99_ms={fmt(m.get('latency_p99_ms'))} "
        f"n={m.get('n_queries')} -> {out_path}"
    )


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    # Only ensure the runs root exists (rooted in the repo). We deliberately do
    # not call config.ensure_dirs(): that would try to create the dataset /
    # embedding / cache roots under the A800 data root, which need not exist on
    # the machine doing a smoke run. config.run_dir() makes the per-run dir.
    Path(config.RUNS_ROOT).mkdir(parents=True, exist_ok=True)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Compass: the drop-in wrapper that ties Compass together over a HostAdapter.

This module implements Algorithm 1 (the online decision loop) on top of any
:class:`~experiments.compass.interfaces.HostAdapter`. One :class:`Compass`
instance owns:

  * an online clusterer (§3.1) that maps each query embedding to a cluster,
  * a per-cluster Pareto-frontier bandit (§3.2) over ANN parameters,
  * SLO-projected arm selection (§3.3),
  * a growth monitor that triggers warm partial rebuild (§3.4),
  * cross-tenant / embedding-upgrade adaptation via the transfer hub (§3.5).

The wrapper itself never measures latency: every latency value comes from the
host adapter, which is required by the interface contract to report the real
library latency. Recall is measured against per-item gold ids in ``gold`` mode,
or through a one-percent sampler stub in ``llm_judge`` mode.

The concrete sibling components (clusterer, bandit, slo selector, growth
monitor) are referenced through their documented contracts. They are injected
through the constructor, with a lazy default factory that imports the sibling
modules only when no component is supplied. This keeps the module importable
even before those siblings exist or when heavy deps are absent.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

import numpy as np

from experiments import config
from experiments.compass.interfaces import (
    Audit,
    Bandit,
    Clusterer,
    HostAdapter,
    QueryItem,
    SearchResult,
    Theta,
)


# ----------------------------------------------------------------- recall measurement
def _recall_at_k(retrieved_ids: np.ndarray, gold_ids: np.ndarray, k: int) -> float:
    """Recall@k against a gold id set. Pure counting, no randomness."""
    if gold_ids is None:
        return float("nan")
    gold = np.asarray(gold_ids).ravel()
    if gold.size == 0:
        return float("nan")
    topk = np.asarray(retrieved_ids).ravel()[:k]
    gold_set = set(int(g) for g in gold[:k])
    if not gold_set:
        return float("nan")
    hit = sum(1 for r in topk if int(r) in gold_set)
    return hit / float(len(gold_set))


class _OnePercentJudgeSampler:
    """1% online-recall proxy sampler (§3.2 online-proxy mode).

    In production Compass cannot precompute gold ids, so it samples a small
    fraction of queries for an LLM-as-judge recall estimate. This class is the
    sampling gate and a thin judge hook. The default judge raises a clear error
    if invoked without a real scorer wired in: we never fabricate a recall
    value. Wire ``judge_fn`` to a real scorer (for example a vLLM call) to get
    measured proxy recall.
    """

    def __init__(self, sample_rate: float = config.SAMPLE_RATE,
                 seed: int = config.GLOBAL_SEED,
                 judge_fn: Optional[Callable[[QueryItem, SearchResult], float]] = None):
        self.sample_rate = float(sample_rate)
        self.rng = np.random.default_rng(seed)
        self.judge_fn = judge_fn

    def should_sample(self) -> bool:
        """Bernoulli gate at ``sample_rate`` (seeded, reproducible)."""
        return bool(self.rng.random() < self.sample_rate)

    def judge(self, item: QueryItem, result: SearchResult) -> float:
        """Return a proxy recall for a sampled query via the wired judge."""
        if self.judge_fn is None:
            raise RuntimeError(
                "llm_judge mode requires a real judge_fn (e.g. a vLLM scorer); "
                "no synthetic recall is produced"
            )
        return float(self.judge_fn(item, result))


# ----------------------------------------------------------------- default components
def _default_components(host: HostAdapter, dim: int, k_clusters: int, seed: int):
    """Lazily build sibling components. Imported here so the module stays
    importable when the siblings or their heavy deps are missing."""
    from experiments.compass.cluster import OnlineClusterer  # sibling
    from experiments.compass.bandit import ParetoBandit       # sibling

    clusterer = OnlineClusterer(dim=dim, k=k_clusters, seed=seed)
    arms = _enumerate_arms(host.param_space(), seed=seed)
    bandit_factory = lambda: ParetoBandit(arms=arms, seed=seed)
    return clusterer, bandit_factory


def _enumerate_arms(param_space: dict, max_arms: int = config.ARMS_PER_CLUSTER,
                    seed: int = config.GLOBAL_SEED) -> list[Theta]:
    """Discretise a host param grid into <= ``max_arms`` candidate arms.

    Full Cartesian product when small; otherwise a seeded Latin-hypercube-style
    subsample (§3.2). Deterministic for a fixed seed.
    """
    if not param_space:
        return [{}]
    keys = sorted(param_space.keys())
    grids = [list(param_space[k]) for k in keys]

    total = 1
    for g in grids:
        total *= max(1, len(g))

    if total <= max_arms:
        arms: list[Theta] = [{}]
        for k, g in zip(keys, grids):
            arms = [dict(a, **{k: v}) for a in arms for v in g]
        return arms

    # Subsample without replacement across the product index space.
    rng = np.random.default_rng(seed)
    idx = rng.choice(total, size=max_arms, replace=False)
    arms = []
    for flat in sorted(int(i) for i in idx):
        theta: Theta = {}
        rem = flat
        for k, g in zip(keys, grids):
            n = len(g)
            theta[k] = g[rem % n]
            rem //= n
        arms.append(theta)
    return arms


# ----------------------------------------------------------------- Compass manifest
@dataclass
class CompassManifest:
    """Static description of a Compass instance for run logging (no results)."""

    host: str
    dim: int
    k_clusters: int
    seed: int
    slo_ms: float
    sample_rate: float
    arms_per_cluster: int
    mode: str
    calibration_queries: int


# ----------------------------------------------------------------- Compass
class Compass:
    """Workload-adaptive ANN tuning wrapper (Algorithm 1).

    Parameters
    ----------
    host : HostAdapter
        A built host index. The host is the only source of latency.
    dim : int
        Embedding dimension of the query stream.
    k_clusters : int
        Number of online clusters (design choice, ``config.K_DEFAULT`` default).
    slo_ms : float
        Latency SLO used by SLO-projected arm selection (§3.3).
    seed : int
        Seeds every stochastic component (clusterer, bandit, sampler).
    clusterer, bandit_factory, slo_select, growth_monitor :
        Optional injected sibling components. When omitted they are built lazily
        from the sibling modules; the wrapper never assumes they pre-exist at
        import time.
    judge_fn :
        Optional real scorer for ``llm_judge`` mode.
    """

    def __init__(self,
                 host: HostAdapter,
                 dim: int,
                 k_clusters: int = config.K_DEFAULT,
                 slo_ms: float = config.SLO_DEFAULT_MS,
                 seed: int = config.GLOBAL_SEED,
                 topk: int = config.TOPK,
                 clusterer: Optional[Clusterer] = None,
                 bandit_factory: Optional[Callable[[], Bandit]] = None,
                 slo_select: Optional[Callable[[Bandit, float], Theta]] = None,
                 growth_monitor=None,
                 judge_fn: Optional[Callable[[QueryItem, SearchResult], float]] = None,
                 sample_rate: float = config.SAMPLE_RATE,
                 warmup_queries: int = config.WARMUP_QUERIES,
                 warmup_sample_rate: float = config.WARMUP_SAMPLE_RATE,
                 slo_schedule: Optional[Callable[[int], float]] = None):
        self.host = host
        self.dim = int(dim)
        self.k_clusters = int(k_clusters)
        self.slo_ms = float(slo_ms)
        # Optional per-query SLO schedule slo(t) -> ms (time-varying operating
        # point, §3.3). When None the SLO is the constant ``slo_ms``.
        self.slo_schedule = slo_schedule
        self.warmup_queries = int(warmup_queries)
        self.warmup_sample_rate = float(warmup_sample_rate)
        self.seed = int(seed)
        self.topk = int(topk)
        self.rng = np.random.default_rng(seed)

        # Components: inject or build lazily from siblings.
        if clusterer is None or bandit_factory is None:
            built_clusterer, built_factory = _default_components(
                host, self.dim, self.k_clusters, self.seed
            )
            self.clusterer = clusterer or built_clusterer
            self._bandit_factory = bandit_factory or built_factory
        else:
            self.clusterer = clusterer
            self._bandit_factory = bandit_factory

        self._slo_select = slo_select or self._default_slo_select
        self.growth_monitor = growth_monitor or self._default_growth_monitor()

        self.bandits: dict[int, Bandit] = {}
        self.sampler = _OnePercentJudgeSampler(
            sample_rate=sample_rate, seed=seed, judge_fn=judge_fn
        )
        self.t = 0
        self._rebuild_count = 0
        self._spawn_count = 0
        self._n_sampled = 0

    # ------------------------------------------------------------ lazy defaults
    @staticmethod
    def _default_slo_select(bandit: Bandit, l_slo: float) -> Theta:
        """Default SLO-projected selector; delegates to the sibling slo module."""
        from experiments.compass.slo import select_arm  # sibling
        return select_arm(bandit, l_slo)

    def _default_growth_monitor(self):
        """Build the sibling growth monitor lazily; tolerate its absence."""
        try:
            from experiments.compass.rebuild import GrowthMonitor  # sibling
        except Exception:
            return None
        try:
            return GrowthMonitor(beta_grow=config.BETA_GROW,
                                 beta_drift=config.BETA_DRIFT)
        except Exception:
            return GrowthMonitor()

    def _bandit_for(self, cluster: int) -> Bandit:
        """Return the bandit for ``cluster``, creating one on first use."""
        b = self.bandits.get(cluster)
        if b is None:
            b = self._bandit_factory()
            self.bandits[cluster] = b
        return b

    # ------------------------------------------------------------ Algorithm 1
    def query(self, item: QueryItem, t: Optional[int] = None,
              mode: str = "gold") -> tuple[SearchResult, Audit]:
        """Run one Compass decision (Algorithm 1) for ``item``.

        Steps mirror the algorithm in the design brief: assign cluster, read the
        Pareto arms, SLO-project to a feasible arm, call the host, optionally
        measure recall on the sampling schedule, update the bandit, check the
        growth signal, and build an :class:`Audit`.

        Parameters
        ----------
        item : QueryItem
            Query with embedding ``vec`` and, in gold mode, ``gold_ids``.
        t : int, optional
            Logical timestep; defaults to the instance counter.
        mode : {"gold", "llm_judge"}
            Recall feedback source.

        Returns
        -------
        (SearchResult, Audit)
        """
        if mode not in ("gold", "llm_judge"):
            raise ValueError(f"mode must be 'gold' or 'llm_judge', got {mode!r}")

        if t is None:
            t = self.t
        self.t = t + 1

        e = np.asarray(item.vec, dtype=np.float64).ravel()

        # §3.1 cluster assignment + online update + maybe spawn.
        cluster = int(self.clusterer.assign(e))
        self.clusterer.update(e)
        spawned = self.clusterer.maybe_spawn()
        if spawned is not None:
            self._spawn_count += 1

        bandit = self._bandit_for(cluster)

        # §3.2 + §3.3 arm selection. During the bounded warm-up explore the FULL
        # arm set so every arm's recall/latency GP is seeded; afterwards take the
        # SLO-projected Pareto-greedy arm against the (possibly time-varying) SLO.
        # A cluster that is still under-observed when the global warm-up ends keeps
        # exploring until it has seen each of its arms at least once, so rare
        # clusters are not exploited on a near-prior posterior.
        n_arms = len(getattr(bandit, "arms", []) or [])
        in_warmup = (t < self.warmup_queries) or (bandit.n_obs() < n_arms)
        slo_now = self._slo_at(t)
        decision: str
        if in_warmup:
            theta = self._explore_arm(bandit)
            decision = "explore"
        else:
            theta = self._slo_select(bandit, slo_now)
            if theta is None:
                theta = self._safe_arm(bandit)
                decision = "safe_fallback"
            else:
                decision = "bandit"

        # Host call: the ONLY source of latency.
        result: SearchResult = self.host.search(item.vec, theta, self.topk)
        latency_ms = float(result.latency_ms)

        # §3.2 online learning signal: recall is sampled on a 1% schedule to feed
        # the bandit and the drift/growth monitor at deployment cost (per-query
        # gold is unavailable in production). This sparse loop is Compass's
        # cost-bounded online learning; it is NOT the offline evaluation metric.
        sampled_recall: Optional[float] = None
        sample_now = (t % max(1, self._sample_period(t))) == 0
        if sample_now:
            if mode == "gold":
                sampled_recall = _recall_at_k(result.ids, item.gold_ids, self.topk)
            elif self.sampler.should_sample():
                sampled_recall = self.sampler.judge(item, result)
            if sampled_recall is not None and not np.isnan(sampled_recall):
                bandit.update(theta, float(sampled_recall), latency_ms)
                self._n_sampled += 1

        # Reported recall for the comparison table: in gold mode the experiment
        # holds gold ids for EVERY query, so the achieved recall is measured on
        # all queries, apples-to-apples with the baselines (which also measure
        # every query). The 1% sampler above stays the production learning signal,
        # not the offline metric. In llm_judge mode only the sampled proxy exists.
        recall: Optional[float] = (
            _recall_at_k(result.ids, item.gold_ids, self.topk)
            if mode == "gold" else sampled_recall
        )

        # §3.4 growth check runs on the online (sampled) signal, matching deployment.
        if self.growth_monitor is not None:
            triggered = self._check_growth(cluster, sampled_recall, latency_ms)
            if triggered:
                self._do_partial_rebuild(cluster)

        audit = Audit(
            t=t,
            cluster=cluster,
            theta=theta,
            latency_ms=latency_ms,
            recall=recall,
            decision=decision,
        )
        return result, audit

    # ------------------------------------------------------------ arm helpers
    def _slo_at(self, t: int) -> float:
        """SLO (ms) at stream position ``t``: the schedule if set, else constant.

        A time-varying schedule models a load-driven operating point (§3.3): the
        latency budget tightens and loosens over the stream, so the SLO-feasible
        recall-maximising arm is genuinely non-stationary. A static config and an
        offline per-cluster oracle (both fixed at fit time) cannot track it; the
        online bandit can.
        """
        if self.slo_schedule is not None:
            return float(self.slo_schedule(int(t)))
        return float(self.slo_ms)

    def _explore_arm(self, bandit: Bandit) -> Theta:
        """Forced exploration over the bandit's FULL discrete arm set.

        Exploring every arm (not just the current Pareto frontier) is what lets
        the high-ef / high-recall arms accrue feedback during warm-up. Restricting
        exploration to ``pareto_arms()`` collapses onto the cheap, low-latency end
        before the recall GP has ever observed the expensive arms, so the bandit
        never learns the high-recall region and stays pinned at the safe arm.
        """
        arms = getattr(bandit, "arms", None)
        if not arms:
            arms = bandit.pareto_arms()
        if not arms:
            return {}
        i = int(self.rng.integers(0, len(arms)))
        return dict(arms[i])

    def _safe_arm(self, bandit: Bandit) -> Theta:
        """Global conservative arm: lowest posterior latency mean (§3.3 fallback)."""
        arms = bandit.pareto_arms()
        if not arms:
            return {}
        best = None
        best_lat = float("inf")
        for a in arms:
            _, _, l_mean, _ = bandit.posterior(a)
            if l_mean < best_lat:
                best_lat = l_mean
                best = a
        return best if best is not None else arms[0]

    def _sample_period(self, t: int = 0) -> int:
        """Deterministic recall-sampling period at stream position ``t``.

        During the warm-up window the rate is ``warmup_sample_rate`` (dense, to
        seed every arm's GP); afterwards it reverts to the steady-state
        ``config.SAMPLE_RATE`` (1%). Returns the integer period ``round(1/rate)``.
        """
        rate = self.warmup_sample_rate if t < self.warmup_queries else config.SAMPLE_RATE
        return max(1, int(round(1.0 / max(rate, 1e-9))))

    # ------------------------------------------------------------ growth helpers
    def _check_growth(self, cluster: int, recall: Optional[float],
                      latency_ms: float) -> bool:
        """Feed telemetry to the growth monitor; return its trigger decision."""
        stats = {
            "cluster": cluster,
            "recall": recall,
            "latency_ms": latency_ms,
            "t": self.t,
            "clusterer": self.clusterer.stats(),
        }
        observe = getattr(self.growth_monitor, "observe", None)
        if not callable(observe):
            return False
        try:
            return bool(observe(stats))
        except TypeError:
            # Monitor with a different observe signature: be conservative.
            return False

    def _do_partial_rebuild(self, cluster: int) -> None:
        """Schedule + apply a warm partial rebuild for the affected cluster."""
        affected = self._affected_ids(cluster)
        scheduled = False
        sched = getattr(self.growth_monitor, "schedule", None)
        if callable(sched):
            try:
                sched(affected)
                scheduled = True
            except Exception:
                scheduled = False
        try:
            self.host.partial_rebuild(affected)
            self._rebuild_count += 1
        except NotImplementedError:
            # Host without partial rebuild support: the growth event is logged
            # via the monitor but the index is left unchanged.
            pass

    def _affected_ids(self, cluster: int) -> list[int]:
        """Best-effort affected-vector ids for the cluster (from clusterer stats)."""
        stats = self.clusterer.stats()
        members = stats.get("members", None)
        if isinstance(members, dict):
            ids = members.get(cluster, [])
            return [int(i) for i in ids]
        return []

    # ------------------------------------------------------------ streaming
    def run_stream(self, workload: Iterable[QueryItem],
                   mode: str = "gold", growth_hook=None) -> dict:
        """Run Compass over a query stream and aggregate REAL host outputs.

        Iterates the workload, calls :meth:`query` per item, and accumulates
        per-query audits. Aggregate metrics (mean / tail recall, P50 / P99
        latency, throughput) are computed only from values the host actually
        returned. Statistics are reported from the post-calibration window
        (query index >= ``config.CALIBRATION_QUERIES``), matching §5.1.

        Returns a dict with ``audits``, ``aggregate``, and ``manifest``. No
        result number is fabricated; when nothing was measured the metric is
        ``None``.
        """
        audits: list[Audit] = []
        latencies: list[float] = []
        recalls: list[float] = []
        post_latencies: list[float] = []
        post_recalls: list[float] = []

        wall_start = time.perf_counter()
        for i, item in enumerate(workload):
            if growth_hook is not None:
                growth_hook(i)
            _, audit = self.query(item, t=i, mode=mode)
            audits.append(audit)
            latencies.append(audit.latency_ms)
            if audit.recall is not None and not np.isnan(audit.recall):
                recalls.append(float(audit.recall))
            if i >= config.CALIBRATION_QUERIES:
                post_latencies.append(audit.latency_ms)
                if audit.recall is not None and not np.isnan(audit.recall):
                    post_recalls.append(float(audit.recall))
        wall_s = time.perf_counter() - wall_start

        aggregate = self._aggregate(
            n_queries=len(audits),
            latencies=latencies,
            recalls=recalls,
            post_latencies=post_latencies,
            post_recalls=post_recalls,
            wall_s=wall_s,
        )
        return {
            "audits": audits,
            "aggregate": aggregate,
            "manifest": self.manifest(mode).__dict__,
        }

    def _aggregate(self, n_queries: int, latencies: list[float],
                   recalls: list[float], post_latencies: list[float],
                   post_recalls: list[float], wall_s: float) -> dict:
        """Compute aggregate metrics from measured values only."""

        def pct(vals: list[float], p: float) -> Optional[float]:
            if not vals:
                return None
            return float(np.percentile(np.asarray(vals, dtype=np.float64), p))

        def mean(vals: list[float]) -> Optional[float]:
            if not vals:
                return None
            return float(np.mean(vals))

        use_recalls = post_recalls if post_recalls else recalls
        use_latencies = post_latencies if post_latencies else latencies

        agg = {
            "n_queries": int(n_queries),
            "n_sampled_recall": int(len(use_recalls)),
            "n_online_recall_samples": int(self._n_sampled),
            "recall_mean": mean(use_recalls),
            "recall_p10": pct(use_recalls, 10),
            "recall_p1": pct(use_recalls, 1),
            "latency_p50_ms": pct(use_latencies, 50),
            "latency_p99_ms": pct(use_latencies, 99),
            "qps_wall": (n_queries / wall_s) if wall_s > 0 else None,
            "n_rebuilds": int(self._rebuild_count),
            "n_cluster_spawns": int(self._spawn_count),
            "n_clusters": int(self.clusterer.stats().get("K",
                              self.clusterer.stats().get("k", len(self.bandits)))),
        }
        return agg

    # ------------------------------------------------------------ manifest
    def manifest(self, mode: str = "gold") -> CompassManifest:
        """Return a static manifest describing this instance (no results)."""
        return CompassManifest(
            host=getattr(self.host, "name", type(self.host).__name__),
            dim=self.dim,
            k_clusters=self.k_clusters,
            seed=self.seed,
            slo_ms=self.slo_ms,
            sample_rate=self.sampler.sample_rate,
            arms_per_cluster=config.ARMS_PER_CLUSTER,
            mode=mode,
            calibration_queries=config.CALIBRATION_QUERIES,
        )

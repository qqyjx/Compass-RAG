"""Growth workload regime for Compass (DESIGN_BRIEF S5.1, S3.4).

The growth regime keeps the query mixture stationary but grows the *indexed
data* over time: every ``events_period`` queries (default 10,000) a batch of new
vectors equal to ``config.BETA_GROW`` (5%) of the current base size is ingested
into the host. This is what drives the growth-triggered warm partial rebuild
(S3.4): as the index grows, recall drifts and the data-growth fraction crosses
``BETA_GROW``, and Compass must rebuild affected sub-indexes while staying above
the Proposition-2 recall floor.

The new vectors are REAL pre-embedded vectors drawn from an ingest pool (passage
embeddings withheld from the initial build, or, if none is supplied, a disjoint
slice of the query pool). The workload never fabricates a vector: it only
schedules when real withheld vectors enter the index.

``growth_events`` yields the per-event batches in order. The query stream itself
(``__iter__``) is an IID mixture, identical in spirit to the static regime, so
that any recall change is attributable to data growth rather than query drift.
"""
from __future__ import annotations

from typing import Iterator, Optional, Sequence

import numpy as np

from experiments import config
from experiments.workloads.base import BaseWorkload, _normalize_mix


class GrowthWorkload(BaseWorkload):
    """Stationary-mixture stream with periodic +``BETA_GROW`` data ingestion.

    Parameters
    ----------
    query_emb, n_queries, K, gold_ids, qids, seed:
        See :class:`~experiments.workloads.base.BaseWorkload`.
    ingest_pool:
        Real vectors withheld from the initial index build, ingested in batches
        by :meth:`growth_events`. When ``None`` a disjoint tail slice of the
        query pool is used as a stand-in ingest pool so the regime is still
        runnable, at the cost of a smaller effective query pool.
    base_size:
        Nominal current index size used to size each growth batch
        (``ceil(beta_grow * base_size)``). Defaults to the ingest-pool size so a
        smoke run produces at least one event; on the A800 the runner passes the
        real built-index size.
    events_period:
        Number of queries between growth events (S5.1 fixes this at 10,000).
    beta_grow:
        Fractional growth per event (``config.BETA_GROW`` = 0.05 by default).
    mix:
        Optional fixed length-``K`` mixture; uniform when omitted.
    """

    name = "growth"

    def __init__(
        self,
        query_emb: np.ndarray,
        n_queries: Optional[int] = None,
        K: int = config.K_DEFAULT,
        gold_ids: Optional[Sequence[Optional[np.ndarray]]] = None,
        qids: Optional[Sequence[str]] = None,
        seed: int = config.GLOBAL_SEED,
        ingest_pool: Optional[np.ndarray] = None,
        base_size: Optional[int] = None,
        events_period: int = 10_000,
        beta_grow: float = config.BETA_GROW,
        mix: Optional[Sequence[float]] = None,
    ) -> None:
        # When no ingest pool is supplied, carve a disjoint tail slice off the
        # query pool so growth still has real vectors to add without reusing
        # query rows as both queries and newly indexed data.
        self._borrowed_ingest = ingest_pool is None
        if self._borrowed_ingest:
            qe = np.asarray(query_emb, dtype=np.float64)
            n = qe.shape[0]
            cut = max(1, int(n * 0.8)) if n >= 5 else n
            query_part = qe[:cut]
            ingest = qe[cut:] if cut < n else qe[:0]
            gold_part = None
            if gold_ids is not None:
                gold_part = list(gold_ids)[:cut]
            qids_part = list(qids)[:cut] if qids is not None else None
            super().__init__(query_part, n_queries=n_queries, K=K,
                             gold_ids=gold_part, qids=qids_part, seed=seed)
            self._ingest = np.asarray(ingest, dtype=np.float32)
        else:
            super().__init__(query_emb, n_queries=n_queries, K=K,
                             gold_ids=gold_ids, qids=qids, seed=seed)
            self._ingest = np.asarray(ingest_pool, dtype=np.float32)

        k = len(self._members)
        self._mix_vec = _normalize_mix(mix, k) if mix is not None \
            else np.full(k, 1.0 / max(1, k), dtype=np.float64)

        self.events_period = int(max(1, events_period))
        self.beta_grow = float(beta_grow)
        self._base_size = int(base_size) if base_size is not None else int(self._ingest.shape[0])

    def mix(self, t: int) -> np.ndarray:
        """Stationary mixture for every stream position (growth is data-driven)."""
        return self._mix_vec

    def growth_events(self) -> Iterator[np.ndarray]:
        """Yield successive batches of real new vectors to ingest.

        The number of events is ``floor(n_queries / events_period)``. Each event
        adds ``ceil(beta_grow * running_size)`` vectors drawn in order from the
        ingest pool; running size compounds so later events are larger, matching
        a +``beta_grow`` relative growth per period. Ingest stops when the pool
        is exhausted (no fabricated vectors are ever produced to fill a batch).
        """
        pool = self._ingest
        if pool.shape[0] == 0:
            return
        n_events = self.n_queries // self.events_period
        if n_events <= 0:
            # Short streams (smoke) still exercise one ingest batch so the host
            # add / partial-rebuild path is covered.
            n_events = 1
        cursor = 0
        running = float(max(1, self._base_size))
        for _ in range(n_events):
            batch = int(np.ceil(self.beta_grow * running))
            batch = max(1, batch)
            end = min(cursor + batch, pool.shape[0])
            if end <= cursor:
                break
            chunk = pool[cursor:end]
            cursor = end
            running += chunk.shape[0]
            yield np.ascontiguousarray(chunk, dtype=np.float32)
            if cursor >= pool.shape[0]:
                break

    def manifest(self) -> dict:
        m = super().manifest()
        m.update({
            "events_period": self.events_period,
            "beta_grow": self.beta_grow,
            "ingest_pool_size": int(self._ingest.shape[0]),
            "base_size": int(self._base_size),
            "borrowed_ingest": bool(self._borrowed_ingest),
            "mix": [float(x) for x in self._mix_vec],
        })
        return m

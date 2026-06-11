"""Thin base for host ANN adapters: real-latency timing + recall helpers.

``BaseHost`` re-exports the :class:`HostAdapter` contract from
``experiments.compass.interfaces`` and adds shared, host-agnostic utilities that
every concrete adapter needs:

* :meth:`BaseHost.time_call` measures *real* wall-clock latency of a host search
  using :func:`time.perf_counter`. Synthetic latency is forbidden (Iron Law 1).
* :func:`recall_at_k` and :func:`recall_from_result` compute offline-gold recall
  of a returned id set against ground-truth ids.

Concrete adapters (pgvector / FAISS / DiskANN) subclass :class:`BaseHost`,
implement :meth:`build`, :meth:`search`, :meth:`param_space`, and reuse the
timing/recall helpers here. Nothing in this module fabricates results.
"""
from __future__ import annotations

import time
from typing import Callable, Sequence, Tuple

import numpy as np

from experiments.compass.interfaces import HostAdapter, SearchResult, Theta

__all__ = ["BaseHost", "HostAdapter", "SearchResult", "recall_at_k", "recall_from_result"]


def recall_at_k(retrieved_ids: Sequence[int], gold_ids: Sequence[int], k: int) -> float:
    """Offline-gold recall@k: |retrieved[:k] ∩ gold[:k]| / |gold[:k]|.

    Returns ``0.0`` when there is no gold set, so callers never divide by zero.
    """
    if gold_ids is None or len(gold_ids) == 0:
        return 0.0
    gold = set(int(g) for g in list(gold_ids)[:k])
    if not gold:
        return 0.0
    got = set(int(r) for r in list(retrieved_ids)[:k])
    return len(got & gold) / float(len(gold))


def recall_from_result(result: SearchResult, gold_ids: Sequence[int], k: int) -> float:
    """Convenience: recall@k of a :class:`SearchResult` against ``gold_ids``."""
    return recall_at_k(result.ids, gold_ids, k)


class BaseHost(HostAdapter):
    """Common machinery for concrete host adapters.

    Subclasses MUST set ``self.name`` and implement :meth:`build`,
    :meth:`search`, and :meth:`param_space`. They should route the actual
    library call through :meth:`time_call` so latency is measured uniformly and
    truthfully with a monotonic clock.
    """

    name: str = "base"

    def time_call(self, fn: Callable[[], Tuple[np.ndarray, np.ndarray]]) -> SearchResult:
        """Run ``fn`` (one real host search) and wrap it with measured latency.

        ``fn`` returns ``(ids, dists)`` from the underlying library. The elapsed
        wall-clock time in milliseconds is taken from :func:`time.perf_counter`
        around the call only, excluding any Python-side bookkeeping done after.
        """
        t0 = time.perf_counter()
        ids, dists = fn()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        ids = np.asarray(ids).reshape(-1).astype(np.int64)
        dists = np.asarray(dists, dtype=np.float64).reshape(-1)
        return SearchResult(ids=ids, dists=dists, latency_ms=latency_ms)

    # The abstract methods below are restated so static checkers see BaseHost as
    # still-abstract; concrete adapters override them.
    def build(self, vectors: np.ndarray, build_params: Theta) -> None:  # pragma: no cover
        raise NotImplementedError

    def search(self, q: np.ndarray, theta: Theta, k: int) -> SearchResult:  # pragma: no cover
        raise NotImplementedError

    def param_space(self) -> dict:  # pragma: no cover
        raise NotImplementedError

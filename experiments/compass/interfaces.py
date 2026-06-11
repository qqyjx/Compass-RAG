"""Abstract contracts shared by every Compass experiment module.

Implementations live in:
  - hosts/*_adapter.py      -> HostAdapter
  - baselines/*.py          -> Baseline
  - workloads/*.py          -> Workload
  - compass/{cluster,bandit,slo,rebuild,transfer,wrapper}.py

Keeping the signatures here lets each leaf module be written independently and
still integrate. Nothing here computes or stores results.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, Optional, Sequence

import numpy as np

# ----------------------------------------------------------------- core records
Theta = dict          # ANN parameters, e.g. {"ef_search": 64, "k_rerank": 0}


@dataclass
class SearchResult:
    ids: np.ndarray          # shape (k,) int
    dists: np.ndarray        # shape (k,) float
    latency_ms: float


@dataclass
class QueryItem:
    qid: str
    vec: np.ndarray          # embedded query, shape (dim,)
    gold_ids: Optional[np.ndarray] = None   # ground-truth top-k ids for offline-gold recall
    meta: dict = field(default_factory=dict)


@dataclass
class Audit:
    t: int
    cluster: int
    theta: Theta
    latency_ms: float
    recall: Optional[float]
    decision: str            # "bandit" | "safe_fallback" | "explore"


# ----------------------------------------------------------------- host ANN library
class HostAdapter(ABC):
    """Wraps a concrete ANN library (pgvector / FAISS / DiskANN ...).

    Adapters MUST measure real latency from the real library. Synthetic latency
    is forbidden (Iron Law 1).
    """

    name: str

    @abstractmethod
    def build(self, vectors: np.ndarray, build_params: Theta) -> None:
        """Build/load the index over ``vectors`` (shape (n, dim))."""

    @abstractmethod
    def search(self, q: np.ndarray, theta: Theta, k: int) -> SearchResult:
        """Run one ANN query at runtime params ``theta``; return ids+dists+measured latency."""

    @abstractmethod
    def param_space(self) -> dict:
        """Return the tunable runtime-parameter grid for this host."""

    def partial_rebuild(self, affected_ids: Sequence[int]) -> None:  # optional
        """Warm partial rebuild over affected vectors (§3.4). Default: no-op."""
        raise NotImplementedError

    def add(self, vectors: np.ndarray) -> None:  # optional, for growth regime
        raise NotImplementedError


# ----------------------------------------------------------------- baselines
class Baseline(ABC):
    name: str

    @abstractmethod
    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        """Offline preparation (e.g. dev-set grid for static-best). May be a no-op."""

    @abstractmethod
    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        """Pick ANN params for query ``q`` (most baselines ignore q -> global θ)."""


# ----------------------------------------------------------------- workloads
class Workload(ABC):
    """Yields a query stream realising a regime (static/drift/growth/multiclass)."""

    name: str

    @abstractmethod
    def __iter__(self) -> Iterator[QueryItem]:
        ...

    @abstractmethod
    def growth_events(self) -> Iterator[np.ndarray]:
        """For the growth regime: batches of new vectors to ingest. Else empty."""


# ----------------------------------------------------------------- Compass components
class Clusterer(ABC):
    @abstractmethod
    def assign(self, e: np.ndarray) -> int: ...
    @abstractmethod
    def update(self, e: np.ndarray) -> None: ...
    @abstractmethod
    def maybe_spawn(self) -> Optional[int]:
        """Spawn a new cluster from the pending bucket if it is full; return new id or None."""
    @abstractmethod
    def stats(self) -> dict: ...


class Bandit(ABC):
    """Per-cluster Pareto-frontier contextual bandit over Theta."""

    @abstractmethod
    def pareto_arms(self) -> list[Theta]: ...
    @abstractmethod
    def posterior(self, theta: Theta) -> tuple[float, float, float, float]:
        """Return (recall_mean, recall_sd, latency_mean, latency_sd)."""
    @abstractmethod
    def update(self, theta: Theta, recall: float, latency_ms: float) -> None: ...
    @abstractmethod
    def n_obs(self) -> int: ...
    def set_prior(self, mean_map: dict) -> None:  # for cross-tenant transfer (§3.5.2)
        raise NotImplementedError
    def export_posterior_mean(self) -> dict:      # donor side of transfer
        raise NotImplementedError

"""Host ANN adapters for Compass + a ``get_host`` factory keyed by ``config.HOSTS``.

Every adapter measures *real* latency from the real ANN library (Iron Law 1).
Construction is lazy: importing this package never imports faiss / psycopg /
diskannpy, so the suite stays importable on a machine missing those libraries.
The heavy import fires only when an adapter is actually built or queried.

Usage::

    from experiments.hosts import get_host
    host = get_host("pgvector_hnsw")
    host.build(vectors, {"m": 16, "ef_construction": 200})
    res = host.search(q, {"ef_search": 64}, k=10)   # res.latency_ms is measured

``get_host`` accepts any key in ``experiments.config.HOSTS``. The hosts authored
in this assignment are: pgvector_hnsw, pgvector_ivfflat, faiss_hnsw,
faiss_ivfpq, diskann. The aux hosts spann / milvus_hnsw are owned by other
modules; requesting them raises a clear error if their adapter is absent.
"""
from __future__ import annotations

from typing import Any, Callable, Dict

from experiments.compass.interfaces import HostAdapter
from experiments import config

from experiments.hosts.base import BaseHost, recall_at_k, recall_from_result

__all__ = [
    "get_host",
    "HOST_REGISTRY",
    "BaseHost",
    "HostAdapter",
    "recall_at_k",
    "recall_from_result",
]


def _make_pgvector_hnsw(**kw) -> HostAdapter:
    from experiments.hosts.pgvector_adapter import PgvectorHNSW
    return PgvectorHNSW(**kw)


def _make_pgvector_ivfflat(**kw) -> HostAdapter:
    from experiments.hosts.pgvector_adapter import PgvectorIVFFlat
    return PgvectorIVFFlat(**kw)


def _make_faiss_hnsw(**kw) -> HostAdapter:
    from experiments.hosts.faiss_hnsw_adapter import FaissHNSW
    return FaissHNSW(**kw)


def _make_faiss_ivfpq(**kw) -> HostAdapter:
    from experiments.hosts.faiss_ivfpq_adapter import FaissIVFPQ
    return FaissIVFPQ(**kw)


def _make_diskann(**kw) -> HostAdapter:
    from experiments.hosts.diskann_adapter import DiskANN
    return DiskANN(**kw)


# Map config.HOSTS keys -> lazy constructor. Keys not listed here are aux hosts
# (spann, milvus_hnsw) owned by sibling adapters.
HOST_REGISTRY: Dict[str, Callable[..., HostAdapter]] = {
    "pgvector_hnsw": _make_pgvector_hnsw,
    "pgvector_ivfflat": _make_pgvector_ivfflat,
    "faiss_hnsw": _make_faiss_hnsw,
    "faiss_ivfpq": _make_faiss_ivfpq,
    "diskann": _make_diskann,
}


def get_host(name: str, **kwargs: Any) -> HostAdapter:
    """Construct the :class:`HostAdapter` registered under ``name``.

    ``name`` must be a key of ``experiments.config.HOSTS``. ``kwargs`` are passed
    to the adapter constructor (e.g. ``m`` / ``ef_construction`` for HNSW,
    ``nlist`` / ``pq_m`` for IVFPQ, ``table`` for pgvector). Raises
    ``KeyError`` for an unknown host and a descriptive error for aux hosts that
    have no adapter in this package.
    """
    if name not in config.HOSTS:
        raise KeyError(
            f"unknown host {name!r}; valid hosts are {sorted(config.HOSTS)}"
        )
    factory = HOST_REGISTRY.get(name)
    if factory is None:
        spec = config.HOSTS[name]
        raise NotImplementedError(
            f"host {name!r} (adapter module {spec.adapter!r}) is an auxiliary "
            f"host owned by a separate adapter module not provided here. "
            f"Adapters available in experiments.hosts: {sorted(HOST_REGISTRY)}."
        )
    return factory(**kwargs)

"""Workload regimes for Compass + a ``get_workload`` factory keyed by ``config.REGIMES``.

The four regimes (static / drift / growth / multiclass) all subclass
:class:`~experiments.workloads.base.BaseWorkload`; each realises one of the
workload structures in DESIGN_BRIEF S5.1. A regime is a deterministic, seeded
query stream over a pool of real pre-embedded query vectors; it only orders real
inputs and never fabricates a measured outcome.

Usage::

    from experiments.workloads import get_workload
    wl = get_workload("drift", query_emb=Q, gold_ids=gold, n_queries=20_000)
    for item in wl:           # item is a QueryItem
        ...
    for batch in wl.growth_events():   # non-empty only for the growth regime
        host.add(batch)

``get_workload`` accepts any key in ``experiments.config.REGIMES`` and forwards
keyword arguments to the concrete regime constructor.
"""
from __future__ import annotations

from typing import Any, Callable, Dict

from experiments import config
from experiments.compass.interfaces import Workload

from experiments.workloads.base import (
    BaseWorkload,
    make_clustered_queries,
    cluster_query_pool,
)
from experiments.workloads.static import StaticWorkload
from experiments.workloads.drift import DriftWorkload
from experiments.workloads.growth import GrowthWorkload
from experiments.workloads.multiclass import MultiClassWorkload

__all__ = [
    "get_workload",
    "WORKLOAD_REGISTRY",
    "BaseWorkload",
    "Workload",
    "StaticWorkload",
    "DriftWorkload",
    "GrowthWorkload",
    "MultiClassWorkload",
    "make_clustered_queries",
    "cluster_query_pool",
]


# Map config.REGIMES keys -> regime constructor.
WORKLOAD_REGISTRY: Dict[str, Callable[..., Workload]] = {
    "static": StaticWorkload,
    "drift": DriftWorkload,
    "growth": GrowthWorkload,
    "multiclass": MultiClassWorkload,
}


def get_workload(name: str, **kwargs: Any) -> Workload:
    """Construct the :class:`Workload` registered under ``name``.

    ``name`` must be a key of ``experiments.config.REGIMES`` (static / drift /
    growth / multiclass). ``kwargs`` are passed to the regime constructor; every
    regime requires at least ``query_emb`` (the pool of pre-embedded query
    vectors), and accepts ``n_queries`` / ``K`` / ``gold_ids`` / ``qids`` /
    ``seed``. Raises ``KeyError`` for an unknown regime.
    """
    if name not in config.REGIMES:
        raise KeyError(
            f"unknown regime {name!r}; valid regimes are {list(config.REGIMES)}"
        )
    factory = WORKLOAD_REGISTRY.get(name)
    if factory is None:  # pragma: no cover - registry kept in sync with REGIMES
        raise NotImplementedError(
            f"regime {name!r} is declared in config.REGIMES but has no constructor "
            f"registered in workloads.WORKLOAD_REGISTRY."
        )
    return factory(**kwargs)

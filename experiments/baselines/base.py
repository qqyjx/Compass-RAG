"""Baseline base module: re-export the ``Baseline`` contract and shared helpers.

Every concrete baseline (static_best, faiss_auto, cluster_oracle, random_pareto,
ottertune_gp, and the published-method adapter stubs) imports from here so the
class contract stays in one place. The contract itself lives in
``experiments.compass.interfaces`` and is re-exported unchanged.

Two small numpy-only helpers are provided so baselines stay runnable with no
heavy dependency: ``recall_at_k`` (offline-gold recall of one ANN result) and
``grid_iter`` (cartesian product over a host ``param_space()`` dict). Neither
fabricates a measurement: ``recall_at_k`` is computed from the real ids returned
by a real ``HostAdapter.search`` against the ground-truth ids in ``QueryItem``.
"""
from __future__ import annotations

import itertools
from typing import Iterable, Iterator, Sequence

import numpy as np

from experiments.compass.interfaces import (  # re-export
    Baseline,
    HostAdapter,
    QueryItem,
    SearchResult,
    Theta,
)

__all__ = [
    "Baseline",
    "HostAdapter",
    "QueryItem",
    "SearchResult",
    "Theta",
    "recall_at_k",
    "grid_iter",
    "grid_size",
]


def recall_at_k(retrieved_ids: np.ndarray, gold_ids: np.ndarray, k: int) -> float:
    """Offline-gold recall@k of a single query.

    Defined as ``|retrieved[:k] ∩ gold[:k]| / |gold[:k]|`` using set membership,
    the standard ANN recall convention. Returns ``float('nan')`` when no gold is
    available so callers can drop unjudged queries rather than count them as 0.

    Args:
        retrieved_ids: ids returned by the host for this query (any length ≥ k).
        gold_ids: ground-truth nearest-neighbour ids for this query.
        k: cut-off (Compass uses ``config.TOPK`` = 10).
    """
    if gold_ids is None or len(gold_ids) == 0:
        return float("nan")
    gold = set(int(x) for x in np.asarray(gold_ids).ravel()[:k])
    if not gold:
        return float("nan")
    got = set(int(x) for x in np.asarray(retrieved_ids).ravel()[:k])
    return len(got & gold) / float(len(gold))


def grid_iter(param_space: dict) -> Iterator[Theta]:
    """Yield every ``Theta`` in the cartesian product of a host ``param_space()``.

    ``param_space`` maps a runtime knob name to a list of admissible values, e.g.
    ``{"ef_search": [16, 32, 64], "m": [16, 32]}``. Order is deterministic
    (insertion order of the dict, then list order) so grid search is reproducible.
    An empty ``param_space`` yields a single empty ``Theta`` (host has no tunable
    runtime knob), which keeps the search loop well-defined.
    """
    if not param_space:
        yield {}
        return
    keys = list(param_space.keys())
    value_lists: Sequence[Iterable] = [list(param_space[k]) for k in keys]
    for combo in itertools.product(*value_lists):
        yield {k: v for k, v in zip(keys, combo)}


def grid_size(param_space: dict) -> int:
    """Number of arms in the full grid (1 when there is no tunable knob)."""
    n = 1
    for v in param_space.values():
        n *= max(1, len(list(v)))
    return n

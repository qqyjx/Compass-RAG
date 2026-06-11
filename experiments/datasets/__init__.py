"""Dataset + embedding access for Compass.

Re-exports the loader API so callers can use a short import path::

    from experiments.datasets import (
        load_dataset, make_smoke_subset, precompute_gold, load_embeddings,
    )

The heavy retrieval libraries (``datasets``, ``beir``) are imported lazily inside
:mod:`experiments.datasets.loaders`, so importing this package never pulls them
in. Nothing here fabricates a measured result: loaders read real corpora,
embeddings are real persisted model outputs, and gold ids are exact nearest
neighbours of those embeddings.
"""
from __future__ import annotations

from experiments.datasets.loaders import (
    load_dataset,
    make_smoke_subset,
    precompute_gold,
    load_embeddings,
    load_embedding_ids,
)

__all__ = [
    "load_dataset",
    "make_smoke_subset",
    "precompute_gold",
    "load_embeddings",
    "load_embedding_ids",
]

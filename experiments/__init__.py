"""Compass experiment package.

This package holds the runnable experiment harness for the Compass submission:
host ANN adapters, baselines, workload regimes, the Compass wrapper, the run
driver (:mod:`experiments.run_compass`), the result aggregator
(:mod:`experiments.sync_results`), and the figure/table analysis modules.

Importing this package is intentionally cheap. No heavy dependency (faiss,
psycopg, torch, GPy, matplotlib, datasets) is imported here; every such import
is guarded inside the module that needs it so the package stays importable on a
machine that is missing those libraries. Shared constants and paths live in
:mod:`experiments.config`; the abstract contracts live in
:mod:`experiments.compass.interfaces`.
"""
from __future__ import annotations

__all__ = ["config"]

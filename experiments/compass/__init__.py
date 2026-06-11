"""Compass method components (DESIGN_BRIEF section 3).

Submodules implement the five-stage wrapper described in the design brief:

  * :mod:`experiments.compass.cluster`   zero-supervision online clustering (3.1)
  * :mod:`experiments.compass.bandit`    per-cluster Pareto-frontier bandit (3.2)
  * :mod:`experiments.compass.slo`       SLO-projected arm selection (3.3)
  * :mod:`experiments.compass.rebuild`   growth-triggered warm partial rebuild (3.4)
  * :mod:`experiments.compass.transfer`  adaptation and cross-tenant transfer (3.5)
  * :mod:`experiments.compass.wrapper`   the online decision loop, Algorithm 1

The abstract contracts shared by every component live in
:mod:`experiments.compass.interfaces`. This package module imports nothing heavy
so that importing :mod:`experiments.compass` never drags in faiss / GPy / torch.
"""
from __future__ import annotations

__all__ = ["interfaces"]

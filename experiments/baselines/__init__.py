"""Baseline registry + ``get_baseline`` factory for the Compass comparison.

The concrete baselines live in sibling modules and all conform to the
:class:`experiments.compass.interfaces.Baseline` contract (``fit`` / ``choose``).
This package exposes a single ``get_baseline(name, **kwargs)`` factory keyed by
``config.MAIN_BASELINES`` / ``config.FOOTNOTE_BASELINES`` so the run driver can
build any baseline by its config name.

Construction is lazy: importing this package never imports faiss, psycopg, or a
heavy GP backend, nor any published method's upstream package. The concrete class
is imported only when its baseline is actually requested. The published-method
adapters (``adaivf`` / ``rabitq`` / ``leanvec`` / ``vexless``) are registered the
same way; each guards its own optional upstream dependency internally and falls
back to a documented best-effort or raises ``NotImplementedError`` with the
upstream URL, so importing this package and constructing the adapter never
requires the upstream package to be installed.
"""
from __future__ import annotations

from typing import Any, Callable, Dict

from experiments import config
from experiments.compass.interfaces import Baseline

__all__ = ["get_baseline", "available_baselines", "BASELINE_REGISTRY", "Baseline"]


def _make_static_best(**kw) -> Baseline:
    from experiments.baselines.static_best import StaticBest
    return StaticBest(**kw)


def _make_faiss_auto(**kw) -> Baseline:
    from experiments.baselines.faiss_auto import FaissAuto
    return FaissAuto(**kw)


def _make_adaivf(**kw) -> Baseline:
    from experiments.baselines.adaivf import AdaIVF
    return AdaIVF(**kw)


def _make_rabitq(**kw) -> Baseline:
    from experiments.baselines.rabitq import RaBitQ
    return RaBitQ(**kw)


def _make_leanvec(**kw) -> Baseline:
    from experiments.baselines.leanvec import LeanVec
    return LeanVec(**kw)


def _make_vexless(**kw) -> Baseline:
    from experiments.baselines.vexless import Vexless
    return Vexless(**kw)


def _make_cluster_oracle(**kw) -> Baseline:
    from experiments.baselines.cluster_oracle import ClusterOracle
    return ClusterOracle(**kw)


def _make_temporal_oracle(**kw) -> Baseline:
    from experiments.baselines.temporal_oracle import TemporalOracle
    return TemporalOracle(**kw)


def _make_random_pareto(**kw) -> Baseline:
    from experiments.baselines.random_pareto import RandomPareto
    return RandomPareto(**kw)


def _make_ottertune_gp(**kw) -> Baseline:
    from experiments.baselines.ottertune_gp import OtterTuneGP
    return OtterTuneGP(**kw)


# config name -> lazy constructor. Keys cover config.MAIN_BASELINES +
# config.FOOTNOTE_BASELINES (everything in config.ALL_METHODS except "compass",
# which is the method under test and is built by the runner from the wrapper).
BASELINE_REGISTRY: Dict[str, Callable[..., Baseline]] = {
    "static_best": _make_static_best,
    "faiss_auto": _make_faiss_auto,
    "adaivf": _make_adaivf,
    "rabitq": _make_rabitq,
    "cluster_oracle": _make_cluster_oracle,
    "temporal_oracle": _make_temporal_oracle,
    "leanvec": _make_leanvec,
    "vexless": _make_vexless,
    "random_pareto": _make_random_pareto,
    "ottertune_gp": _make_ottertune_gp,
}


def available_baselines() -> list[str]:
    """Baseline names this factory can build (``config.ALL_METHODS`` minus ``compass``)."""
    return [m for m in config.ALL_METHODS if m in BASELINE_REGISTRY]


def get_baseline(name: str, **kwargs: Any) -> Baseline:
    """Construct the :class:`Baseline` registered under ``name``.

    ``name`` must be one of ``config.ALL_METHODS`` excluding ``"compass"`` (the
    method under test, built via ``experiments.compass.wrapper.Compass``).
    ``kwargs`` are forwarded to the baseline constructor (for example ``slo_ms`` /
    ``seed`` / ``k``); each baseline defaults these from ``config`` when omitted.

    The published-method adapters (``adaivf`` / ``rabitq`` / ``leanvec`` /
    ``vexless``) construct fine without their upstream packages: each guards its
    optional dependency internally and decides at ``fit`` time whether to run a
    documented best-effort or raise ``NotImplementedError`` with the upstream URL.

    Raises ``ValueError`` for ``"compass"``, ``KeyError`` for an unknown method,
    and ``ImportError`` (naming the missing piece) if a baseline module cannot be
    imported because an optional dependency is absent.
    """
    if name == "compass":
        raise ValueError(
            "get_baseline('compass') is invalid; build Compass via "
            "experiments.compass.wrapper.Compass, not the baseline factory."
        )
    factory = BASELINE_REGISTRY.get(name)
    if factory is None:
        if name in config.ALL_METHODS:
            raise KeyError(
                f"method {name!r} is in config.ALL_METHODS but has no baseline "
                f"constructor registered; known baselines: {sorted(BASELINE_REGISTRY)}."
            )
        raise KeyError(
            f"unknown baseline {name!r}; known baselines: {sorted(BASELINE_REGISTRY)}."
        )
    try:
        return factory(**kwargs)
    except ImportError as exc:  # optional dep missing for just this one baseline
        raise ImportError(
            f"baseline {name!r} could not be constructed: an optional dependency "
            f"is missing ({exc}). Install it on the run machine or drop this "
            f"baseline from the run matrix."
        ) from exc

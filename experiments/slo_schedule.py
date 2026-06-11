"""Time-varying, host-relative SLO schedules for Compass (DESIGN_BRIEF S3.3, S5.1).

The latency SLO is the *operating point* on the recall-latency Pareto frontier:
a tight SLO forces a cheap, low-recall arm; a loose SLO admits an expensive,
high-recall arm. The measured per-host arm sweep (``experiments/analysis``)
shows the SLO-optimal arm moves monotonically across the selective band
(``config.SLO_BANDS_MS``), so a *moving* SLO makes the optimal index parameter
genuinely non-stationary in time -- something a single static config and an
offline per-cluster oracle (both fixed at fit time) cannot track, but the online
bandit can.

Each of the four regimes is realised as a distinct non-stationarity *pattern* in
the operating point, all reproducible from a fixed seed:

* ``static``     -- stationary operating point (constant ``mid`` SLO). Control.
* ``drift``      -- smoothly drifting operating point (sinusoid sweeping the
                    band), the regime where the optimum migrates continuously.
* ``growth``     -- constant SLO; the non-stationarity is *data driven* (the
                    index grows, so a fixed arm's latency/recall drift). Handled
                    by the growth ingestion path, not the SLO; the schedule is
                    constant here.
* ``multiclass`` -- abruptly switching operating points (square wave between the
                    tight and loose ends), the hardest case: the optimum jumps.

The SLO governs MEAN per-query latency (see ``config.SLO_BANDS_MS``): the bandit
learns mean latency accurately and it is stable under shared-host contention,
unlike p99 whose heavy tail here is a co-tenant-load artefact. p50/p99 are still
reported for transparency.

A schedule is a pure function ``slo(t) -> ms`` so the *same* object is shared by
(a) the Compass wrapper's SLO-projected selector, (b) the offline temporal-oracle
upper bound, and (c) the windowed SLO-attainment metric, guaranteeing every
method is judged against the identical operating point at each ``t``.
"""
from __future__ import annotations

import math
from typing import Callable

from experiments import config


def band_for(host: str) -> dict:
    """Return the selective MEAN-latency SLO band for ``host``.

    Falls back to a band derived from ``config.SLO_DEFAULT_MS`` for hosts without
    a measured entry, so an unswept host is still runnable (its band is just not
    frontier-calibrated).
    """
    band = config.SLO_BANDS_MS.get(host)
    if band is not None:
        return dict(band)
    mid = float(config.SLO_DEFAULT_MS)
    return {"tight": 0.5 * mid, "mid": mid, "loose": 2.0 * mid}


def make_slo_schedule(regime: str, host: str, n_queries: int,
                      seed: int = config.GLOBAL_SEED) -> Callable[[int], float]:
    """Build the SLO schedule ``slo(t) -> ms`` for a (regime, host) pair.

    Parameters
    ----------
    regime:
        One of ``config.REGIMES``. Determines the non-stationarity pattern.
    host:
        Host name; selects the selective mean-latency band from
        ``config.SLO_BANDS_MS``.
    n_queries:
        Stream length; sets the period of the drift sinusoid / multiclass square
        wave so the pattern completes a fixed number of cycles over the stream.
    seed:
        Reserved for future per-instance phase jitter; the schedules are
        deterministic functions of ``t`` so the benchmark is byte-reproducible.

    Returns
    -------
    Callable[[int], float]
        ``slo(t)`` in milliseconds, valid for ``0 <= t < n_queries`` (and
        clamped-safe outside that range).
    """
    band = band_for(host)
    tight, mid, loose = float(band["tight"]), float(band["mid"]), float(band["loose"])
    n = max(1, int(n_queries))

    if regime == "static":
        def slo(t: int) -> float:
            return mid
        return slo

    if regime == "drift":
        # Smooth sinusoid sweeping the full band, 1.5 cycles over the stream so
        # the operating point both rises and falls (no single config is best
        # throughout). Centre/amplitude span [tight, loose].
        ctr = 0.5 * (loose + tight)
        amp = 0.5 * (loose - tight)
        cycles = 1.5

        def slo(t: int) -> float:
            phase = 2.0 * math.pi * cycles * (float(t) / n)
            return float(ctr + amp * math.sin(phase))
        return slo

    if regime == "growth":
        # Constant operating point; the non-stationarity is the growing index
        # (latency/recall of a fixed arm drift as data is ingested), handled by
        # the growth ingestion path, not the SLO.
        def slo(t: int) -> float:
            return mid
        return slo

    if regime == "multiclass":
        # Square wave: abrupt operating-point switches between the loose and
        # tight ends, 6 segments over the stream. The optimum jumps, so a method
        # must re-find the frontier after each switch.
        n_segments = 6
        seg = max(1, n // n_segments)

        def slo(t: int) -> float:
            return loose if (int(t) // seg) % 2 == 0 else tight
        return slo

    # Unknown regime: constant mid SLO (defensive default).
    def slo(t: int) -> float:
        return mid
    return slo


def schedule_mean(regime: str, host: str, n_queries: int,
                  seed: int = config.GLOBAL_SEED) -> float:
    """Mean SLO over the stream -- the single operating point a static baseline
    is fairly fit against (it cannot adapt, so it gets the time-averaged SLO).

    Computed by sampling the schedule on a coarse grid; exact for the constant
    and square-wave schedules and accurate for the sinusoid.
    """
    slo = make_slo_schedule(regime, host, n_queries, seed)
    n = max(1, int(n_queries))
    step = max(1, n // 256)
    vals = [slo(t) for t in range(0, n, step)]
    return float(sum(vals) / len(vals))


def manifest(regime: str, host: str, n_queries: int,
             seed: int = config.GLOBAL_SEED) -> dict:
    """Static description of the schedule for run logging (no results)."""
    band = band_for(host)
    return {
        "regime": regime,
        "host": host,
        "band_ms": band,
        "slo_metric": "mean_latency_ms",
        "n_queries": int(n_queries),
        "slo_mean_ms": schedule_mean(regime, host, n_queries, seed),
    }

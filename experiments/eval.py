"""Metric and statistical-test helpers for the Compass experiments.

Everything here is a pure function over measured values. Nothing in this module
fabricates a result: callers pass in ids returned by a real host search, real
gold-id sets, and real per-query latencies, and these helpers reduce them to the
recall / latency / throughput summaries and significance tests reported in the
paper.

Functions
---------
recall_at_k(pred_ids, gold_ids, k)
    Single-query recall@k against a gold id set.
recall_summary(per_query_recall)
    Aggregate a list of per-query recalls into {mean, p10, p1}.
latency_summary(latencies)
    Latency tail summary {p50, p99} over measured per-query latencies.
throughput_at_slo(latencies, slo_ms)
    Effective throughput in queries per second restricted to SLO-feasible queries.
wilcoxon_holm(pairs_dict)
    Paired Wilcoxon signed-rank test per comparison with Holm-Bonferroni
    correction across comparisons. SciPy is guarded.
cliffs_delta(a, b)
    Cliff's delta effect size between two samples (no SciPy needed).

The only optional dependency is SciPy, used by :func:`wilcoxon_holm` for the
signed-rank statistic. It is imported lazily inside that function; when SciPy is
absent the function returns a clearly-marked unavailable record rather than a
fabricated p-value. ``numpy`` is the single hard dependency.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------- recall
def recall_at_k(pred_ids: Sequence[int], gold_ids: Sequence[int], k: int) -> float:
    """Recall@k of one query: ``|pred[:k] ∩ gold[:k]| / |gold[:k]|``.

    Uses set membership, the standard ANN recall convention. Returns
    ``float('nan')`` when no gold set is available so callers can drop unjudged
    queries instead of scoring them as zero. ``pred_ids`` may be longer than
    ``k``; only the first ``k`` are scored on each side.

    Parameters
    ----------
    pred_ids:
        Ids returned by the host for this query.
    gold_ids:
        Ground-truth nearest-neighbour ids for this query.
    k:
        Cut-off (Compass uses ``config.TOPK`` = 10).
    """
    if gold_ids is None:
        return float("nan")
    gold_arr = np.asarray(gold_ids).ravel()
    if gold_arr.size == 0:
        return float("nan")
    gold = set(int(x) for x in gold_arr[:k])
    if not gold:
        return float("nan")
    pred = set(int(x) for x in np.asarray(pred_ids).ravel()[:k])
    return len(pred & gold) / float(len(gold))


def recall_summary(per_query_recall: Sequence[float]) -> Dict[str, Optional[float]]:
    """Summarise per-query recalls into ``{mean, p10, p1}``.

    ``p10`` and ``p1`` are the 10th and 1st percentiles, the tail-recall figures
    the paper reports (a low p1 means a few clusters are badly served). NaN
    entries are dropped before aggregation. Returns ``None`` for every field when
    no finite recall is present, so an empty input never invents a number.
    """
    vals = _finite(per_query_recall)
    if vals.size == 0:
        return {"mean": None, "p10": None, "p1": None}
    return {
        "mean": float(np.mean(vals)),
        "p10": float(np.percentile(vals, 10)),
        "p1": float(np.percentile(vals, 1)),
    }


# ----------------------------------------------------------------- latency
def latency_summary(latencies: Sequence[float]) -> Dict[str, Optional[float]]:
    """Summarise measured per-query latencies into ``{p50, p99}`` milliseconds.

    The p99 tail is the headline latency figure (Compass must keep it within the
    SLO). Non-finite entries are dropped. Returns ``None`` fields for an empty
    input rather than fabricating a latency.
    """
    vals = _finite(latencies)
    if vals.size == 0:
        return {"p50": None, "p99": None}
    return {
        "p50": float(np.percentile(vals, 50)),
        "p99": float(np.percentile(vals, 99)),
    }


def throughput_at_slo(latencies: Sequence[float], slo_ms: float) -> Optional[float]:
    """Effective throughput in queries/second under a latency SLO.

    Counts only queries whose measured latency is within ``slo_ms`` and divides
    that count by the total measured wall time those queries took. This reports
    the rate at which the system answers SLO-feasible queries, which is the QPS
    figure the paper compares across methods. Returns ``None`` when there is no
    measured latency, never a fabricated rate.

    The total time is summed from the same per-query latencies, so the figure is
    derived entirely from measured values; no synthetic timing is introduced.
    """
    vals = _finite(latencies)
    if vals.size == 0:
        return None
    feasible = vals[vals <= float(slo_ms)]
    total_s = float(np.sum(vals)) / 1000.0
    if total_s <= 0.0:
        return None
    return float(feasible.size) / total_s


def slo_attainment(latencies: Sequence[float], slos: Sequence[float],
                   n_windows: int = 20) -> Optional[float]:
    """Windowed mean-latency SLO-attainment rate under a (possibly time-varying) SLO.

    The SLO governs MEAN latency (it is the operating point the bandit controls
    and the only latency statistic that is stable under shared-host contention).
    The stream is split into ``n_windows`` equal contiguous windows; a window is
    *attained* iff its mean measured latency is within its mean SLO. The returned
    rate is ``attained_windows / n_windows`` in ``[0, 1]``.

    ``latencies`` and ``slos`` are aligned per-query sequences (``slos[i] =
    slo(t_i)``). Windowing (rather than a per-query ``lat <= slo`` count) matches
    the mean-latency SLO semantics and is robust to per-query tail noise. Returns
    ``None`` when there is nothing to score.
    """
    lat = np.asarray(latencies, dtype=np.float64).ravel()
    slo = np.asarray(slos, dtype=np.float64).ravel()
    n = int(min(lat.size, slo.size))
    if n == 0:
        return None
    lat = lat[:n]
    slo = slo[:n]
    w = int(max(1, min(n_windows, n)))
    attained = 0
    counted = 0
    for ix in np.array_split(np.arange(n), w):
        if ix.size == 0:
            continue
        counted += 1
        if float(np.mean(lat[ix])) <= float(np.mean(slo[ix])):
            attained += 1
    if counted == 0:
        return None
    return float(attained) / float(counted)


# ----------------------------------------------------------------- significance
def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Cliff's delta effect size between samples ``a`` and ``b``.

    ``delta = P(a > b) - P(a < b)`` over all cross pairs, in ``[-1, 1]``. A
    positive delta means ``a`` tends to exceed ``b``. Computed by rank counting
    in ``O((n+m) log(n+m))`` so it scales to the full per-cluster recall vectors.
    Returns ``None`` when either sample is empty. No SciPy needed.
    """
    av = _finite(a)
    bv = _finite(b)
    n, m = av.size, bv.size
    if n == 0 or m == 0:
        return None
    # Rank-based count of (a_i > b_j) minus (a_i < b_j) without the O(nm) loop.
    av_sorted = np.sort(av)
    # For each b_j: count of a > b_j and a < b_j via search-sorted boundaries.
    less = np.searchsorted(av_sorted, bv, side="left")      # a < b_j
    greater = n - np.searchsorted(av_sorted, bv, side="right")  # a > b_j
    more_count = int(np.sum(greater))
    less_count = int(np.sum(less))
    return (more_count - less_count) / float(n * m)


def wilcoxon_holm(
    pairs_dict: Mapping[str, Tuple[Sequence[float], Sequence[float]]],
    alternative: str = "two-sided",
) -> Dict[str, dict]:
    """Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction.

    ``pairs_dict`` maps a comparison label to a ``(treatment, baseline)`` pair of
    equal-length sequences, for example per-cluster recall of Compass versus a
    baseline. Each comparison runs a paired Wilcoxon signed-rank test on the
    measured differences; the resulting p-values are corrected across comparisons
    by the Holm step-down procedure. Cliff's delta is reported alongside as the
    effect size.

    SciPy supplies the signed-rank statistic and is imported lazily. When SciPy
    is unavailable, or a pair has too few non-zero differences for the test, the
    record is marked ``available=False`` with ``p_raw=None`` instead of inventing
    a p-value.

    Returns
    -------
    dict
        ``label -> {statistic, p_raw, p_holm, reject_holm, n, cliffs_delta,
        available, note}``. The ``p_holm`` ordering follows Holm over the
        comparisons whose raw p-value is available.
    """
    try:
        from scipy.stats import wilcoxon  # guarded heavy dep
        have_scipy = True
    except Exception:  # pragma: no cover - environment guard
        have_scipy = False

    out: Dict[str, dict] = {}
    raw: list[Tuple[str, float]] = []

    for label, (treat, base) in pairs_dict.items():
        t = np.asarray(treat, dtype=np.float64).ravel()
        b = np.asarray(base, dtype=np.float64).ravel()
        n = int(min(t.size, b.size))
        rec = {
            "statistic": None,
            "p_raw": None,
            "p_holm": None,
            "reject_holm": None,
            "n": n,
            "cliffs_delta": cliffs_delta(t[:n], b[:n]) if n else None,
            "available": False,
            "note": "",
        }
        if not have_scipy:
            rec["note"] = "scipy not installed; signed-rank p-value unavailable"
            out[label] = rec
            continue
        if n < 1:
            rec["note"] = "empty pair"
            out[label] = rec
            continue
        diff = t[:n] - b[:n]
        if np.count_nonzero(diff) < 1:
            rec["note"] = "all paired differences are zero; test undefined"
            out[label] = rec
            continue
        try:
            stat, p = wilcoxon(t[:n], b[:n], alternative=alternative,
                               zero_method="wilcox")
        except ValueError as exc:
            rec["note"] = f"wilcoxon undefined: {exc}"
            out[label] = rec
            continue
        rec["statistic"] = float(stat)
        rec["p_raw"] = float(p)
        rec["available"] = True
        out[label] = rec
        raw.append((label, float(p)))

    # Holm-Bonferroni step-down over the available raw p-values.
    if raw:
        raw_sorted = sorted(raw, key=lambda kv: kv[1])
        m = len(raw_sorted)
        prev = 0.0
        for rank, (label, p) in enumerate(raw_sorted):
            adj = min(1.0, (m - rank) * p)
            adj = max(adj, prev)  # enforce monotone non-decreasing p_holm
            prev = adj
            out[label]["p_holm"] = float(adj)
            out[label]["reject_holm"] = bool(adj < 0.05)

    return out


# ----------------------------------------------------------------- internals
def _finite(values: Sequence[float]) -> np.ndarray:
    """Return the finite (non-NaN, non-inf) subset of ``values`` as a 1-D array."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return arr
    return arr[np.isfinite(arr)]

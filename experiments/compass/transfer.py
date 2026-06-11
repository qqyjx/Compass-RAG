"""TransferHub: cross-tenant bandit-prior transfer and embedding-upgrade adaptation.

Implements the two adaptation mechanisms of Compass:

  * §3.5.2 Cross-tenant bandit-prior transfer. A tenant is summarised by a
    fingerprint over its cluster structure. For a fresh tenant we pick the
    fingerprint-nearest converged donors, copy each donor posterior MEAN over
    the arm grid into the receiver bandit prior (variance is left untouched so
    that exploration is preserved), and install a periodic safeguard that
    reverts the receiver to a cold start when its measured reward drifts away
    from the donor prior by more than ``config.BETA_SHIFT``.

  * §3.5.1 Embedding-model upgrade. When the embedder is swapped the vector
    space is reprojected and the old centroids are invalid. We re-embed the
    medoid query of each old cluster to seed the new clusterer, and warm-start
    every per-cluster bandit from the arm-quality ranking of its predecessor
    (the embedding dimension changes but the ANN-parameter semantics do not).

The module imports only ``experiments.config`` and the interface ABCs at the
top level so that it stays importable on a machine without faiss / torch / GPy.
Concrete sibling components (the clusterer, the bandit) are referenced through
their abstract contracts; any heavy dependency they pull in is their concern.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from experiments import config
from experiments.compass.interfaces import Bandit, Clusterer


# ----------------------------------------------------------------- helpers
def _theta_key(theta: dict) -> tuple:
    """Stable hashable key for an arm dict (sorted items)."""
    return tuple(sorted(theta.items()))


def _as_float_array(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).ravel()
    return a


# ----------------------------------------------------------------- fingerprint
@dataclass
class Fingerprint:
    """Compact summary of a tenant's cluster structure (§3.5.2 step 1).

    Fields:
      K            number of live clusters.
      dim_summary  per-dimension distribution summary of the centroid cloud,
                   a fixed-length vector (mean and spread quantiles) that is
                   robust to centroid permutation.
      dist_pct     percentiles of intra-tenant centroid pairwise distances.
    """

    K: int
    dim_summary: np.ndarray
    dist_pct: np.ndarray
    tenant_id: Optional[str] = None

    def to_vector(self) -> np.ndarray:
        """Flatten into a single comparable vector for nearest-donor search."""
        return np.concatenate(
            [np.asarray([float(self.K)]), _as_float_array(self.dim_summary),
             _as_float_array(self.dist_pct)]
        )


# percentile grid used for the distance summary; design constant, not a result
_DIST_PERCENTILES = (10, 25, 50, 75, 90, 99)
_DIM_QUANTILES = (0.5,)  # median per dimension, summarised again across dims


def fingerprint(clusterer_stats: dict, tenant_id: Optional[str] = None) -> Fingerprint:
    """Build a tenant fingerprint from a clusterer ``stats()`` dict (§3.5.2).

    ``clusterer_stats`` follows the contract of ``Clusterer.stats()``. We read,
    when present, ``K`` (live cluster count) and ``centroids`` (array of shape
    (K, dim)). Missing keys degrade gracefully so the fingerprint can still be
    formed from partial telemetry.

    Returns a :class:`Fingerprint`. No randomness, no measurement.
    """
    K = int(clusterer_stats.get("K", clusterer_stats.get("k", 0)))
    centroids = clusterer_stats.get("centroids", None)

    if centroids is None:
        # Fall back to any provided scalar summaries; keep shapes fixed.
        dim_summary = _as_float_array(clusterer_stats.get("dim_summary", [0.0, 0.0, 0.0]))
        dist_pct = _as_float_array(
            clusterer_stats.get("dist_percentiles", [0.0] * len(_DIST_PERCENTILES))
        )
        return Fingerprint(K=K, dim_summary=dim_summary, dist_pct=dist_pct,
                           tenant_id=tenant_id)

    C = np.asarray(centroids, dtype=np.float64)
    if C.ndim == 1:
        C = C.reshape(1, -1)
    if C.shape[0] == 0:
        dim_summary = np.zeros(3, dtype=np.float64)
        dist_pct = np.zeros(len(_DIST_PERCENTILES), dtype=np.float64)
        return Fingerprint(K=K or 0, dim_summary=dim_summary, dist_pct=dist_pct,
                           tenant_id=tenant_id)

    # Dimension-distribution summary: per-dim median, then summarise across dims
    # into a fixed-length vector (mean, std, and the spread of per-dim medians).
    per_dim_median = np.median(C, axis=0)
    dim_summary = np.array(
        [float(per_dim_median.mean()),
         float(per_dim_median.std()),
         float(np.percentile(per_dim_median, 90) - np.percentile(per_dim_median, 10))],
        dtype=np.float64,
    )

    # Centroid pairwise-distance percentiles (permutation invariant).
    if C.shape[0] >= 2:
        diffs = C[:, None, :] - C[None, :, :]
        d = np.sqrt((diffs ** 2).sum(axis=-1))
        iu = np.triu_indices(C.shape[0], k=1)
        pair = d[iu]
        dist_pct = np.percentile(pair, _DIST_PERCENTILES).astype(np.float64)
    else:
        dist_pct = np.zeros(len(_DIST_PERCENTILES), dtype=np.float64)

    return Fingerprint(K=K or C.shape[0], dim_summary=dim_summary,
                       dist_pct=dist_pct, tenant_id=tenant_id)


# ----------------------------------------------------------------- donor selection
@dataclass
class DonorRecord:
    """A converged donor tenant available for transfer."""

    fp: Fingerprint
    bandits: dict = field(default_factory=dict)   # cluster id -> donor Bandit
    tenant_id: Optional[str] = None


def pick_donors(fp: Fingerprint, pool: Sequence[DonorRecord], k: int = 3
                ) -> list[DonorRecord]:
    """Pick the ``k`` fingerprint-nearest donors from ``pool`` (§3.5.2 step 2).

    Distance is the Euclidean distance between fingerprint vectors, with each
    fingerprint vector standardised within the pool so that no single field
    (for example the raw centroid-distance scale) dominates. Returns donors
    sorted nearest first; ties broken by pool order for determinism.
    """
    if not pool:
        return []

    pool = list(pool)
    query_vec = fp.to_vector()
    mats = [d.fp.to_vector() for d in pool]

    # Pad all vectors to a common length so heterogeneous fingerprints compare.
    width = max([query_vec.shape[0]] + [m.shape[0] for m in mats])

    def _pad(v: np.ndarray) -> np.ndarray:
        if v.shape[0] == width:
            return v
        out = np.zeros(width, dtype=np.float64)
        out[: v.shape[0]] = v
        return out

    q = _pad(query_vec)
    M = np.stack([_pad(m) for m in mats], axis=0)

    # Standardise columns by pool std to balance field scales.
    col_std = M.std(axis=0)
    col_std[col_std < 1e-12] = 1.0
    col_mean = M.mean(axis=0)
    Mz = (M - col_mean) / col_std
    qz = (q - col_mean) / col_std

    dists = np.sqrt(((Mz - qz[None, :]) ** 2).sum(axis=1))
    order = np.argsort(dists, kind="stable")
    return [pool[i] for i in order[: max(0, int(k))]]


# ----------------------------------------------------------------- prior transfer
def transfer_prior(donor_bandit: Bandit, receiver_bandit: Bandit) -> dict:
    """Copy donor posterior MEAN into the receiver prior (§3.5.2 step 3).

    The donor exposes its per-arm posterior mean through
    ``export_posterior_mean()`` (interface contract). We install that map as the
    receiver prior via ``set_prior``. We deliberately do NOT transfer variance:
    the receiver keeps wide priors so that the bandit still explores around the
    donor-suggested optimum.

    Returns the mean map that was installed (for audit / logging). Raises a
    clear error if either bandit does not implement the transfer hooks.
    """
    try:
        mean_map = donor_bandit.export_posterior_mean()
    except NotImplementedError as exc:
        raise RuntimeError(
            "donor bandit does not implement export_posterior_mean(); "
            "transfer requires the donor to expose its posterior mean over arms"
        ) from exc

    if not isinstance(mean_map, dict):
        raise RuntimeError(
            "export_posterior_mean() must return a dict mapping arm-key -> mean"
        )

    try:
        receiver_bandit.set_prior(mean_map)
    except NotImplementedError as exc:
        raise RuntimeError(
            "receiver bandit does not implement set_prior(); transfer requires "
            "the receiver to accept a prior mean map"
        ) from exc

    return mean_map


def transfer_prior_multi(donor_bandits: Sequence[Bandit],
                         receiver_bandit: Bandit) -> dict:
    """Multi-donor variant: average the donor posterior means per arm.

    Used for the multi-donor row of the transfer ablation (§5.5.2). Arms present
    in only some donors are averaged over the donors that observed them.
    """
    if not donor_bandits:
        raise RuntimeError("transfer_prior_multi requires at least one donor")

    accum: dict = {}
    count: dict = {}
    for db in donor_bandits:
        try:
            mm = db.export_posterior_mean()
        except NotImplementedError as exc:
            raise RuntimeError(
                "a donor bandit does not implement export_posterior_mean()"
            ) from exc
        for key, val in mm.items():
            accum[key] = accum.get(key, 0.0) + float(val)
            count[key] = count.get(key, 0) + 1

    mean_map = {k: accum[k] / count[k] for k in accum}
    try:
        receiver_bandit.set_prior(mean_map)
    except NotImplementedError as exc:
        raise RuntimeError(
            "receiver bandit does not implement set_prior()"
        ) from exc
    return mean_map


# ----------------------------------------------------------------- safeguard
@dataclass
class SafeguardState:
    """Rolling reward record for the distribution-shift safeguard (§3.5.2 step 4)."""

    donor_mean: float
    window: int = 256
    rewards: list = field(default_factory=list)
    n_seen: int = 0
    n_resets: int = 0
    tripped: bool = False

    def record(self, reward: float) -> None:
        self.rewards.append(float(reward))
        self.n_seen += 1
        if len(self.rewards) > self.window:
            # keep only the most recent ``window`` rewards
            self.rewards = self.rewards[-self.window:]


def safeguard(receiver_bandit: Bandit,
              donor_mean: float,
              state: SafeguardState,
              reward: Optional[float] = None,
              beta_shift: float = config.BETA_SHIFT) -> bool:
    """Distribution-shift safeguard (§3.5.2 step 4).

    Call this on the receiver each time a sampled reward is observed. Every
    ``state.window`` queries (default 256) it compares the windowed mean reward
    against the transferred ``donor_mean``. If the absolute deviation exceeds
    ``beta_shift`` the transferred prior is judged invalid: the receiver is
    reset to a cold start so that the bandit re-explores from uninformative
    priors. The worst case is therefore no worse than starting cold, which is
    the guarantee invoked by Proposition 3.

    Parameters
    ----------
    receiver_bandit : Bandit
        The bandit that received the transferred prior.
    donor_mean : float
        Scalar reference reward of the donor prior (for example the donor mean
        recall at its selected arm).
    state : SafeguardState
        Rolling-window state; updated in place.
    reward : float, optional
        The newly observed reward; if given it is appended before the check.
    beta_shift : float
        Deviation threshold; defaults to ``config.BETA_SHIFT``.

    Returns
    -------
    bool
        True if a cold-start reset was triggered on this call.
    """
    if reward is not None:
        state.record(reward)

    if state.n_seen == 0 or (state.n_seen % state.window) != 0:
        return False

    if not state.rewards:
        return False

    windowed_mean = float(np.mean(state.rewards))
    deviation = abs(windowed_mean - float(donor_mean))
    if deviation > float(beta_shift):
        _cold_start_reset(receiver_bandit)
        state.tripped = True
        state.n_resets += 1
        state.rewards.clear()
        return True
    return False


def _cold_start_reset(receiver_bandit: Bandit) -> None:
    """Revert a receiver bandit to an uninformative prior (cold start).

    Prefers an explicit ``cold_start`` / ``reset`` hook if the concrete bandit
    provides one; otherwise installs an empty prior map through ``set_prior``,
    which by the interface contract clears any transferred prior mean.
    """
    for hook in ("cold_start", "reset"):
        fn = getattr(receiver_bandit, hook, None)
        if callable(fn):
            fn()
            return
    try:
        receiver_bandit.set_prior({})
    except NotImplementedError:
        # No way to reset; surface a clear error rather than silently continuing.
        raise RuntimeError(
            "receiver bandit exposes neither cold_start/reset nor set_prior; "
            "cannot honour the distribution-shift safeguard"
        )


# ----------------------------------------------------------------- embedding upgrade
@dataclass
class UpgradeResult:
    """Outcome of an embedding-model upgrade adaptation (§3.5.1)."""

    new_clusterer: Clusterer
    new_bandits: dict                 # cluster id -> warm-started Bandit
    n_seeded_clusters: int
    n_warmstarted_bandits: int


def embedding_upgrade_adapt(old_clusterer: Clusterer,
                            new_embedder,
                            old_bandits: dict,
                            new_clusterer_factory,
                            new_bandit_factory) -> UpgradeResult:
    """Adapt Compass state across an embedding-model upgrade (§3.5.1).

    Steps:
      1. Read the medoid query of each old cluster from
         ``old_clusterer.stats()`` (key ``medoids``: a list/array of raw query
         vectors or texts, one per cluster).
      2. Re-embed each medoid with ``new_embedder`` to obtain seed points in the
         new vector space, and feed them to a fresh clusterer so the new
         centroids start near the old semantic partition (cluster bootstrap).
      3. Warm-start each new per-cluster bandit from the arm-quality ranking of
         the corresponding old bandit. ANN-parameter semantics are invariant
         across embedding spaces, so the donor mean over arms is a valid prior
         even though the dimension changed.

    Parameters
    ----------
    old_clusterer : Clusterer
        The pre-upgrade clusterer; must expose medoids via ``stats()``.
    new_embedder : callable
        ``new_embedder(x) -> np.ndarray`` in the new space. Accepts a single
        medoid (text or vector) and returns its new embedding.
    old_bandits : dict
        Mapping old-cluster-id -> old Bandit.
    new_clusterer_factory : callable
        ``new_clusterer_factory() -> Clusterer`` builds an empty clusterer in
        the new space (sibling ``cluster.OnlineClusterer`` constructor).
    new_bandit_factory : callable
        ``new_bandit_factory() -> Bandit`` builds an empty per-cluster bandit
        (sibling ``bandit.ParetoBandit`` constructor).

    Returns
    -------
    UpgradeResult
    """
    stats = old_clusterer.stats()
    medoids = stats.get("medoids", None)
    if medoids is None:
        raise RuntimeError(
            "old clusterer stats() exposes no 'medoids'; embedding-upgrade "
            "bootstrap needs one representative query per old cluster"
        )

    new_clusterer = new_clusterer_factory()
    n_seeded = 0
    seed_to_old: list = []
    for old_cid, medoid in enumerate(medoids):
        if medoid is None:
            continue
        new_e = np.asarray(new_embedder(medoid), dtype=np.float64).ravel()
        new_clusterer.update(new_e)
        # Assign the seed to a new cluster id so we can pair bandits below.
        new_cid = new_clusterer.assign(new_e)
        seed_to_old.append((new_cid, old_cid))
        n_seeded += 1

    # Warm-start the bandits: each new cluster inherits the prior of the old
    # bandit it was seeded from.
    new_bandits: dict = {}
    n_warm = 0
    for new_cid, old_cid in seed_to_old:
        nb = new_bandit_factory()
        ob = old_bandits.get(old_cid, None)
        if ob is not None:
            try:
                mean_map = ob.export_posterior_mean()
                nb.set_prior(mean_map)
                n_warm += 1
            except NotImplementedError:
                # Old bandit cannot export, or new bandit cannot accept a prior:
                # the new bandit simply starts cold for this cluster.
                pass
        new_bandits[new_cid] = nb

    return UpgradeResult(
        new_clusterer=new_clusterer,
        new_bandits=new_bandits,
        n_seeded_clusters=n_seeded,
        n_warmstarted_bandits=n_warm,
    )


# ----------------------------------------------------------------- TransferHub
class TransferHub:
    """Coordinates cross-tenant transfer (§3.5.2) and embedding upgrades (§3.5.1).

    The hub holds a pool of converged donor tenants and offers the four-step
    transfer protocol as a single call, plus the embedding-upgrade adaptation.
    All randomness is seeded from ``config.GLOBAL_SEED`` so repeated runs are
    reproducible.
    """

    def __init__(self, seed: int = config.GLOBAL_SEED,
                 beta_shift: float = config.BETA_SHIFT,
                 safeguard_window: int = 256):
        self.rng = np.random.default_rng(seed)
        self.beta_shift = float(beta_shift)
        self.safeguard_window = int(safeguard_window)
        self.pool: list[DonorRecord] = []

    # ---- donor pool management
    def register_donor(self, clusterer_stats: dict, bandits: dict,
                       tenant_id: Optional[str] = None) -> DonorRecord:
        """Register a converged tenant as a transfer donor."""
        fp = fingerprint(clusterer_stats, tenant_id=tenant_id)
        rec = DonorRecord(fp=fp, bandits=dict(bandits), tenant_id=tenant_id)
        self.pool.append(rec)
        return rec

    # ---- fingerprint + donor selection
    def fingerprint(self, clusterer_stats: dict,
                    tenant_id: Optional[str] = None) -> Fingerprint:
        """Build a fingerprint for a tenant (delegates to module fingerprint())."""
        return fingerprint(clusterer_stats, tenant_id=tenant_id)

    def pick_donors(self, fp: Fingerprint, k: int = 3) -> list[DonorRecord]:
        """Pick the k fingerprint-nearest donors from this hub's pool."""
        return pick_donors(fp, self.pool, k=k)

    # ---- one-shot transfer for a receiver tenant
    def transfer_to(self, receiver_fp: Fingerprint,
                    receiver_bandits: dict,
                    k_donors: int = 3,
                    multi_donor: bool = True) -> dict:
        """Run the full transfer protocol for a fresh tenant.

        For each receiver cluster we transfer from the matching cluster of the
        chosen donors. The cluster index is matched positionally; clusters with
        no donor counterpart are left at cold start.

        Returns a per-cluster dict of installed prior maps (for audit). Also
        seeds one :class:`SafeguardState` per receiver cluster, accessible via
        ``self.safeguards`` keyed by cluster id.
        """
        donors = self.pick_donors(receiver_fp, k=k_donors)
        self.safeguards: dict = {}
        installed: dict = {}
        if not donors:
            return installed

        for cid, rbandit in receiver_bandits.items():
            donor_bandits = [d.bandits[cid] for d in donors if cid in d.bandits]
            if not donor_bandits:
                continue
            if multi_donor and len(donor_bandits) > 1:
                mean_map = transfer_prior_multi(donor_bandits, rbandit)
            else:
                mean_map = transfer_prior(donor_bandits[0], rbandit)
            installed[cid] = mean_map
            donor_mean = float(np.mean(list(mean_map.values()))) if mean_map else 0.0
            self.safeguards[cid] = SafeguardState(
                donor_mean=donor_mean, window=self.safeguard_window
            )
        return installed

    def step_safeguard(self, cluster_id: int, receiver_bandit: Bandit,
                       reward: float) -> bool:
        """Feed one observed reward through the safeguard for ``cluster_id``."""
        st = getattr(self, "safeguards", {}).get(cluster_id, None)
        if st is None:
            return False
        return safeguard(receiver_bandit, st.donor_mean, st, reward=reward,
                         beta_shift=self.beta_shift)

    # ---- embedding upgrade passthrough
    def embedding_upgrade(self, old_clusterer: Clusterer, new_embedder,
                          old_bandits: dict, new_clusterer_factory,
                          new_bandit_factory) -> UpgradeResult:
        """Adapt across an embedding-model upgrade (delegates to module fn)."""
        return embedding_upgrade_adapt(
            old_clusterer, new_embedder, old_bandits,
            new_clusterer_factory, new_bandit_factory,
        )

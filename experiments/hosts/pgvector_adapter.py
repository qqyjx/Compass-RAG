"""pgvector host adapters: HNSW and IVFFlat over PostgreSQL 16 + pgvector.

Both adapters speak to a real PostgreSQL server through ``psycopg`` (v3) with the
``pgvector`` Python type registered, so the ``<->`` (L2) distance operator runs
inside the database and latency is the genuine round-trip time of the SQL query.
No synthetic latency anywhere (Iron Law 1).

Connection settings come from the environment:

* ``COMPASS_PG_DSN`` (full libpq DSN), or the standard ``PGHOST`` / ``PGPORT`` /
  ``PGDATABASE`` / ``PGUSER`` / ``PGPASSWORD`` variables.

Heavy imports (``psycopg``, ``pgvector``) are guarded inside methods so this
module stays importable on a machine without PostgreSQL installed; the import
error is raised only when an adapter is actually built or queried.
"""
from __future__ import annotations

import os
import time
from typing import Optional, Sequence

import numpy as np

from experiments.config import GLOBAL_SEED
from experiments.compass.interfaces import SearchResult, Theta
from experiments.hosts.base import BaseHost


def _require_psycopg():
    """Import psycopg + pgvector lazily; raise a clear error if unavailable."""
    try:
        import psycopg  # noqa: F401
        from pgvector.psycopg import register_vector  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on host install
        raise RuntimeError(
            "pgvector adapter needs psycopg>=3.1 and pgvector. Install with "
            "`pip install 'psycopg[binary]>=3.1' pgvector` and run a PostgreSQL 16 "
            "server with the `vector` extension. Original error: %r" % (exc,)
        ) from exc
    import psycopg
    from pgvector.psycopg import register_vector
    return psycopg, register_vector


def _dsn() -> str:
    """Resolve a libpq DSN from the environment (COMPASS_PG_DSN or PG* vars)."""
    dsn = os.environ.get("COMPASS_PG_DSN")
    if dsn:
        return dsn
    parts = []
    for env, key in (("PGHOST", "host"), ("PGPORT", "port"),
                     ("PGDATABASE", "dbname"), ("PGUSER", "user"),
                     ("PGPASSWORD", "password")):
        val = os.environ.get(env)
        if val:
            parts.append(f"{key}={val}")
    return " ".join(parts) if parts else "dbname=compass"


class _PgvectorBase(BaseHost):
    """Shared connect/build/search machinery for both pgvector index types.

    Subclasses set ``self.name``, ``_index_method`` ('hnsw' | 'ivfflat'),
    ``_runtime_guc`` (the GUC that ``search`` tunes per query), and provide the
    index-build options via :meth:`_build_index_sql`.
    """

    _index_method: str = "hnsw"
    _runtime_guc: str = "hnsw.ef_search"

    def __init__(self, table: str = "compass_vectors") -> None:
        self.table = table
        self._dim: Optional[int] = None
        self._conn = None  # lazy psycopg connection

    # ----------------------------------------------------------------- connection
    def _connect(self):
        psycopg, register_vector = _require_psycopg()
        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(_dsn(), autocommit=False)
            with self._conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self._conn.commit()
            register_vector(self._conn)
        return self._conn

    # ----------------------------------------------------------------- build
    def _build_index_sql(self, build_params: Theta) -> str:
        raise NotImplementedError

    def build(self, vectors: np.ndarray, build_params: Theta) -> None:
        """Create the table, bulk-load ``vectors``, and build the ANN index.

        ``vectors`` has shape ``(n, dim)``. The build is deterministic given the
        same input ordering; randomness in the server is out of scope but the
        Python side touches no RNG here.
        """
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        n, dim = vectors.shape
        self._dim = int(dim)
        conn = self._connect()
        idx_name = f"{self.table}_{self._index_method}_idx"
        with conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {self.table} CASCADE")
            cur.execute(
                f"CREATE TABLE {self.table} (id bigint PRIMARY KEY, "
                f"embedding vector({dim}))"
            )
            # COPY is the fast bulk path; ids are the row index 0..n-1.
            with cur.copy(
                f"COPY {self.table} (id, embedding) FROM STDIN WITH (FORMAT BINARY)"
            ) as copy:
                from pgvector.psycopg import Vector
                copy.set_types(["int8", "vector"])
                for i in range(n):
                    copy.write_row((i, Vector(vectors[i])))
            cur.execute(
                f"CREATE INDEX {idx_name} ON {self.table} "
                + self._build_index_sql(build_params)
            )
            cur.execute(f"ANALYZE {self.table}")
        conn.commit()

    # ----------------------------------------------------------------- search
    def search(self, q: np.ndarray, theta: Theta, k: int) -> SearchResult:
        """Run one ``<->`` nearest-neighbour query at runtime params ``theta``.

        The runtime GUC (``hnsw.ef_search`` or ``ivfflat.probes``) is applied
        with ``SET LOCAL`` inside an explicit transaction so it affects only this
        query. Latency is the measured execution time of the SQL ``SELECT``.
        """
        psycopg, _ = _require_psycopg()
        from pgvector.psycopg import Vector
        conn = self._connect()
        guc_val = self._runtime_value(theta)
        qv = Vector(np.ascontiguousarray(q, dtype=np.float32).reshape(-1))
        # Explicit transaction so SET LOCAL is scoped to this single query.
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL {self._runtime_guc} = {guc_val}")

                def _run():
                    cur.execute(
                        f"SELECT id, embedding <-> %s AS dist FROM {self.table} "
                        f"ORDER BY embedding <-> %s LIMIT %s",
                        (qv, qv, int(k)),
                    )
                    rows = cur.fetchall()
                    ids = np.fromiter((r[0] for r in rows), dtype=np.int64,
                                      count=len(rows))
                    dists = np.fromiter((r[1] for r in rows), dtype=np.float64,
                                        count=len(rows))
                    return ids, dists

                return self.time_call(_run)

    def _runtime_value(self, theta: Theta):
        raise NotImplementedError

    # ----------------------------------------------------------------- growth
    def add(self, vectors: np.ndarray) -> None:
        """Insert new vectors (growth regime). Ids continue after the max id."""
        from pgvector.psycopg import Vector
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        conn = self._connect()
        with conn.cursor() as cur:
            cur.execute(f"SELECT COALESCE(MAX(id), -1) FROM {self.table}")
            start = int(cur.fetchone()[0]) + 1
            with cur.copy(
                f"COPY {self.table} (id, embedding) FROM STDIN WITH (FORMAT BINARY)"
            ) as copy:
                copy.set_types(["int8", "vector"])
                for j in range(vectors.shape[0]):
                    copy.write_row((start + j, Vector(vectors[j])))
        conn.commit()

    # ----------------------------------------------------------------- rebuild
    def partial_rebuild(self, affected_ids: Sequence[int]) -> None:
        """Warm partial rebuild (§3.4): REINDEX the ANN index.

        pgvector exposes no per-row HNSW relink, so the rebuild scope is the
        index itself. ``REINDEX INDEX CONCURRENTLY`` keeps the table readable
        during the rebuild, matching the warm-transition contract. ``affected_ids``
        is accepted for interface symmetry and logged-by-count by the caller.
        """
        conn = self._connect()
        idx_name = f"{self.table}_{self._index_method}_idx"
        # CONCURRENTLY must run outside an explicit transaction block.
        prev_autocommit = conn.autocommit
        conn.commit()
        conn.autocommit = True
        try:
            with conn.cursor() as cur:
                cur.execute(f"REINDEX INDEX CONCURRENTLY {idx_name}")
        finally:
            conn.autocommit = prev_autocommit

    def param_space(self) -> dict:
        raise NotImplementedError

    def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            self._conn.close()
        self._conn = None


class PgvectorHNSW(_PgvectorBase):
    """pgvector HNSW index; tunes ``hnsw.ef_search`` at query time (§3.3)."""

    name = "pgvector_hnsw"
    _index_method = "hnsw"
    _runtime_guc = "hnsw.ef_search"

    def __init__(self, table: str = "compass_vectors_hnsw",
                 m: int = 16, ef_construction: int = 200) -> None:
        super().__init__(table=table)
        self._m = int(m)
        self._ef_construction = int(ef_construction)

    def _build_index_sql(self, build_params: Theta) -> str:
        m = int(build_params.get("m", self._m))
        efc = int(build_params.get("ef_construction", self._ef_construction))
        return (f"USING hnsw (embedding vector_l2_ops) "
                f"WITH (m = {m}, ef_construction = {efc})")

    def _runtime_value(self, theta: Theta) -> int:
        return int(theta.get("ef_search", 64))

    def param_space(self) -> dict:
        # Mirror config.HOSTS['pgvector_hnsw'].param_space.
        return {"ef_search": [16, 32, 64, 128, 256], "m": [16, 32]}


class PgvectorIVFFlat(_PgvectorBase):
    """pgvector IVFFlat index; tunes ``ivfflat.probes`` at query time."""

    name = "pgvector_ivfflat"
    _index_method = "ivfflat"
    _runtime_guc = "ivfflat.probes"

    def __init__(self, table: str = "compass_vectors_ivfflat",
                 lists: int = 100) -> None:
        super().__init__(table=table)
        self._lists = int(lists)

    def _build_index_sql(self, build_params: Theta) -> str:
        lists = int(build_params.get("lists", self._lists))
        return (f"USING ivfflat (embedding vector_l2_ops) "
                f"WITH (lists = {lists})")

    def _runtime_value(self, theta: Theta) -> int:
        return int(theta.get("nprobe", theta.get("probes", 8)))

    def param_space(self) -> dict:
        return {"nprobe": [1, 4, 8, 16, 32, 64]}


# Module-level seeding: pgvector index builds are server-side, but keep the
# Python RNG deterministic for any caller-side sampling done around this adapter.
np.random.seed(GLOBAL_SEED)

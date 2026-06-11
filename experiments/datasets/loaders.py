"""Dataset + embedding loaders for Compass (DESIGN_BRIEF S5.1).

Responsibilities:

  * :func:`load_dataset` , load a retrieval dataset by name (msmarco / beir / nq
    / wiki-rag) into ``{"passages", "queries", "qrels"}`` of raw text + relevance
    judgements, using the ``datasets`` / ``beir`` libraries. Heavy imports are
    guarded so this module imports cleanly without them; a clear error fires only
    when a loader path actually needs the missing library.
  * :func:`make_smoke_subset` , cut a tiny in-memory subset (default 1,000
    passages) of a loaded dataset for the ``--smoke`` path. Smoke data lives only
    in memory; the runner writes smoke outputs to ``runs/smoke/`` and never to
    ``results/``.
  * :func:`precompute_gold` , brute-force exact top-``k`` over passage / query
    embeddings, the offline-gold ground truth recall is measured against.
  * :func:`load_embeddings` , read persisted ``.npy`` embeddings from
    ``config.EMB_ROOT`` (written by ``experiments/embed_datasets.py``).

Nothing here produces a measured experimental result. Embeddings are real model
outputs persisted on the experiment host; gold ids are exact nearest neighbours
of those real embeddings; the loaders only read and slice real corpora.

Only numpy is a hard dependency. ``datasets`` and ``beir`` are imported lazily.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from experiments import config


# --------------------------------------------------------------------------- guards
def _require_datasets():
    """Import HuggingFace ``datasets`` lazily; clear error if absent."""
    try:
        import datasets  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "load_dataset needs the HuggingFace `datasets` library. "
            "Install `datasets>=2.18` on the experiment host."
        ) from exc
    import datasets
    return datasets


def _require_beir():
    """Import ``beir`` lazily; clear error if absent."""
    try:
        from beir.datasets.data_loader import GenericDataLoader  # noqa: F401
        from beir import util as beir_util  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "load_dataset('beir', ...) needs the `beir` library. "
            "Install `beir>=2.0` on the experiment host."
        ) from exc
    from beir.datasets.data_loader import GenericDataLoader
    from beir import util as beir_util
    return GenericDataLoader, beir_util


# --------------------------------------------------------------------------- paths
def _dataset_dir(name: str) -> Path:
    return config.DATASET_ROOT / name


def _emb_path(dataset: str, model: str, kind: str) -> Path:
    """Canonical ``.npy`` path for an embedding matrix under ``config.EMB_ROOT``.

    ``kind`` is ``"passages"`` or ``"queries"``. The layout mirrors what
    ``embed_datasets.py`` writes: ``<EMB_ROOT>/<dataset>/<model>/<kind>.npy``.
    """
    return config.EMB_ROOT / dataset / model / f"{kind}.npy"


def _ids_path(dataset: str, model: str, kind: str) -> Path:
    return config.EMB_ROOT / dataset / model / f"{kind}_ids.json"


# --------------------------------------------------------------------------- loaders
def _load_beir(subset: Optional[str], split: str = "test") -> dict:
    """Load a BEIR subset into the common dict shape."""
    GenericDataLoader, beir_util = _require_beir()
    subset = subset or config.BEIR_TENANTS[0]
    base = _dataset_dir("beir")
    data_path = base / subset
    if not data_path.exists():
        url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{subset}.zip"
        beir_util.download_and_unzip(url, str(base))
    corpus, queries, qrels = GenericDataLoader(data_folder=str(data_path)).load(split=split)
    passages = {pid: (doc.get("title", "") + " " + doc.get("text", "")).strip()
                for pid, doc in corpus.items()}
    return {"passages": passages, "queries": dict(queries), "qrels": qrels,
            "meta": {"dataset": "beir", "subset": subset, "split": split}}


def _load_hf_retrieval(name: str) -> dict:
    """Load msmarco / nq from HuggingFace ``datasets`` into the common shape.

    The exact HF config differs per dataset; we keep the mapping explicit and
    raise a clear error if the expected fields are missing rather than guess.
    """
    datasets = _require_datasets()
    spec = {
        "msmarco": {"corpus": ("BeIR/msmarco", "corpus"),
                    "queries": ("BeIR/msmarco", "queries"),
                    "qrels": ("BeIR/msmarco-qrels", "validation")},
        "nq": {"corpus": ("BeIR/nq", "corpus"),
               "queries": ("BeIR/nq", "queries"),
               "qrels": ("BeIR/nq-qrels", "test")},
    }[name]

    corpus_ds = datasets.load_dataset(spec["corpus"][0], spec["corpus"][1])
    queries_ds = datasets.load_dataset(spec["queries"][0], spec["queries"][1])
    qrels_ds = datasets.load_dataset(spec["qrels"][0], split=spec["qrels"][1])

    corpus_split = corpus_ds["corpus"] if "corpus" in corpus_ds else corpus_ds[list(corpus_ds.keys())[0]]
    queries_split = queries_ds["queries"] if "queries" in queries_ds else queries_ds[list(queries_ds.keys())[0]]

    passages = {}
    for row in corpus_split:
        pid = str(row.get("_id", row.get("id")))
        text = (row.get("title", "") + " " + row.get("text", "")).strip()
        passages[pid] = text
    queries = {str(row.get("_id", row.get("id"))): row.get("text", "")
               for row in queries_split}
    qrels: dict = {}
    for row in qrels_ds:
        qid = str(row.get("query-id", row.get("qid")))
        pid = str(row.get("corpus-id", row.get("pid")))
        score = int(row.get("score", 1))
        qrels.setdefault(qid, {})[pid] = score
    return {"passages": passages, "queries": queries, "qrels": qrels,
            "meta": {"dataset": name}}


def _load_wiki_rag() -> dict:
    """Load the Wiki-RAG corpus + RAGAS synthetic QA queries.

    The corpus and synthetic queries are prepared on the experiment host under
    ``config.DATASET_ROOT/wiki-rag`` as JSONL files (``passages.jsonl``,
    ``queries.jsonl``, ``qrels.json``). This loader reads those artefacts; it
    does not synthesise text here. A clear error fires if they are absent.
    """
    base = _dataset_dir("wiki-rag")
    p_path = base / "passages.jsonl"
    q_path = base / "queries.jsonl"
    r_path = base / "qrels.json"
    if not (p_path.exists() and q_path.exists() and r_path.exists()):
        raise RuntimeError(
            "load_dataset('wiki-rag') expects prepared artefacts at "
            f"{base} (passages.jsonl, queries.jsonl, qrels.json). Prepare them on "
            "the experiment host (Wikipedia chunks + RAGAS synthetic QA) first."
        )
    passages = {}
    with p_path.open() as fh:
        for line in fh:
            row = json.loads(line)
            passages[str(row["id"])] = row.get("text", "")
    queries = {}
    with q_path.open() as fh:
        for line in fh:
            row = json.loads(line)
            queries[str(row["id"])] = row.get("text", "")
    with r_path.open() as fh:
        raw = json.load(fh)
    qrels = {str(q): {str(p): int(s) for p, s in d.items()} for q, d in raw.items()}
    return {"passages": passages, "queries": queries, "qrels": qrels,
            "meta": {"dataset": "wiki-rag"}}


def load_dataset(name: str, subset: Optional[str] = None, split: str = "test") -> dict:
    """Load a retrieval dataset into ``{"passages", "queries", "qrels", "meta"}``.

    Parameters
    ----------
    name:
        One of ``config.DATASETS`` (``msmarco`` / ``beir`` / ``nq`` /
        ``wiki-rag``).
    subset:
        BEIR subset name (e.g. ``"fiqa"``); ignored for non-BEIR datasets.
        Defaults to the first ``config.BEIR_TENANTS`` entry for BEIR.
    split:
        Query split to load where the dataset distinguishes splits.

    Returns
    -------
    dict
        ``passages`` maps passage-id -> text; ``queries`` maps query-id -> text;
        ``qrels`` maps query-id -> {passage-id: relevance}; ``meta`` records the
        provenance. Heavy library imports happen here, guarded with clear errors.
    """
    if name not in config.DATASETS:
        raise KeyError(
            f"unknown dataset {name!r}; valid datasets are {sorted(config.DATASETS)}"
        )
    if name == "beir":
        return _load_beir(subset, split=split)
    if name in ("msmarco", "nq"):
        return _load_hf_retrieval(name)
    if name == "wiki-rag":
        return _load_wiki_rag()
    raise NotImplementedError(f"no loader wired for dataset {name!r}")  # pragma: no cover


# --------------------------------------------------------------------------- smoke
def make_smoke_subset(dataset: dict, n: int = 1000, n_queries: Optional[int] = None,
                      seed: int = config.GLOBAL_SEED) -> dict:
    """Cut a tiny in-memory subset of a loaded dataset for ``--smoke``.

    Keeps the first ``n`` passages (deterministic order), all queries that retain
    at least one relevant passage inside the kept subset, and the restricted
    qrels. The result is an in-memory dict of the same shape as
    :func:`load_dataset`; it MUST be used only on the ``runs/smoke/`` path and
    never written to ``results/``.

    Parameters
    ----------
    dataset:
        A dict from :func:`load_dataset`.
    n:
        Number of passages to keep (default 1,000).
    n_queries:
        Optional cap on the number of queries kept after filtering.
    seed:
        Seed for the optional query subsample.
    """
    passages = dataset["passages"]
    queries = dataset["queries"]
    qrels = dataset["qrels"]

    pids = list(passages.keys())[: int(n)]
    kept_pids = set(pids)
    sub_passages = {pid: passages[pid] for pid in pids}

    sub_qrels: dict = {}
    for qid, rels in qrels.items():
        kept = {pid: s for pid, s in rels.items() if pid in kept_pids and int(s) > 0}
        if kept:
            sub_qrels[qid] = kept
    qids = [qid for qid in queries.keys() if qid in sub_qrels]

    if n_queries is not None and len(qids) > int(n_queries):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(qids), size=int(n_queries), replace=False))
        qids = [qids[i] for i in idx]

    sub_queries = {qid: queries[qid] for qid in qids}
    sub_qrels = {qid: sub_qrels[qid] for qid in qids}
    return {
        "passages": sub_passages,
        "queries": sub_queries,
        "qrels": sub_qrels,
        "meta": {**dataset.get("meta", {}), "smoke": True,
                 "n_passages": len(sub_passages), "n_queries": len(sub_queries)},
    }


# --------------------------------------------------------------------------- gold
def precompute_gold(passage_emb: np.ndarray, query_emb: np.ndarray,
                    k: int = config.TOPK, batch_size: int = 1024,
                    metric: str = "ip") -> np.ndarray:
    """Brute-force exact top-``k`` passage ids for each query (offline gold).

    Computes exact nearest neighbours by full similarity, the ground truth that
    offline-gold recall is measured against. Returns an ``(n_queries, k)`` int
    array of passage *row indices* into ``passage_emb``. Queries are processed in
    batches to bound memory. No approximation, no fabrication: this is the exact
    answer key for the real embeddings.

    Parameters
    ----------
    passage_emb:
        Passage embedding matrix ``(n_passages, dim)``.
    query_emb:
        Query embedding matrix ``(n_queries, dim)``.
    k:
        Cut-off (``config.TOPK`` by default).
    batch_size:
        Query rows scored per matrix multiply.
    metric:
        ``"ip"`` for inner product (use on L2-normalised embeddings, equivalent
        to cosine) or ``"l2"`` for squared Euclidean distance.
    """
    P = np.ascontiguousarray(passage_emb, dtype=np.float32)
    Q = np.ascontiguousarray(query_emb, dtype=np.float32)
    n_p = P.shape[0]
    n_q = Q.shape[0]
    kk = int(min(max(1, k), n_p))
    out = np.empty((n_q, kk), dtype=np.int64)
    if metric == "l2":
        p_sq = np.einsum("ij,ij->i", P, P)
    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        qb = Q[start:end]
        if metric == "ip":
            sims = qb @ P.T                      # (b, n_p), higher is better
            idx = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
            order = np.argsort(-np.take_along_axis(sims, idx, axis=1), axis=1)
        elif metric == "l2":
            d = p_sq[None, :] - 2.0 * (qb @ P.T)  # drop constant q_sq (per-row)
            idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
            order = np.argsort(np.take_along_axis(d, idx, axis=1), axis=1)
        else:
            raise ValueError(f"metric must be 'ip' or 'l2', got {metric!r}")
        out[start:end] = np.take_along_axis(idx, order, axis=1)
    return out


# --------------------------------------------------------------------------- embeddings
def load_embeddings(dataset: str, model: str = config.PRIMARY_EMBED,
                    kind: str = "passages", mmap: bool = True) -> np.ndarray:
    """Read a persisted ``.npy`` embedding matrix from ``config.EMB_ROOT``.

    Parameters
    ----------
    dataset:
        Dataset name (key of ``config.DATASETS``).
    model:
        Embedding-model key (key of ``config.EMBED_MODELS``); defaults to
        ``config.PRIMARY_EMBED`` (``bge-large``).
    kind:
        ``"passages"`` or ``"queries"``.
    mmap:
        Memory-map the array (recommended for the large passage matrices) rather
        than loading it fully into RAM.

    Returns
    -------
    np.ndarray
        The embedding matrix ``(n, dim)``. Raises a clear error pointing at
        ``embed_datasets.py`` if the file has not been produced yet.
    """
    if model not in config.EMBED_MODELS:
        raise KeyError(
            f"unknown embedding model {model!r}; valid models are "
            f"{sorted(config.EMBED_MODELS)}"
        )
    path = _emb_path(dataset, model, kind)
    if not path.exists():
        raise FileNotFoundError(
            f"missing embeddings {path}. Produce them first with "
            f"`python -m experiments.embed_datasets --dataset {dataset} "
            f"--model {model}` (writes under config.EMB_ROOT)."
        )
    return np.load(path, mmap_mode="r" if mmap else None)


def load_embedding_ids(dataset: str, model: str = config.PRIMARY_EMBED,
                       kind: str = "passages") -> Optional[list]:
    """Read the row-id sidecar for an embedding matrix, if present.

    ``embed_datasets.py`` writes ``<kind>_ids.json`` next to each matrix so the
    row order of the ``.npy`` can be mapped back to passage / query ids. Returns
    ``None`` when the sidecar is absent.
    """
    path = _ids_path(dataset, model, kind)
    if not path.exists():
        return None
    with path.open() as fh:
        return json.load(fh)

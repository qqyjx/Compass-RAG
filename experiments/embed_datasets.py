"""Embed a retrieval dataset and persist ``.npy`` matrices under ``config.EMB_ROOT``.

This CLI turns the raw text of a dataset (passages + queries from
:func:`experiments.datasets.loaders.load_dataset`) into the fp16 embedding
matrices the experiment harness consumes. It is the one-time preprocessing step
that ``run_compass.py`` and the workload loaders depend on.

Behaviour:

  * encodes with ``config.EMBED_MODELS["bge-large"]`` by default (BGE-large-en-v1.5),
    via FlagEmbedding or sentence-transformers, both imported lazily and guarded
    so this file imports cleanly on a machine without either library;
  * batched encoding with a tqdm progress bar (tqdm itself guarded);
  * writes ``<EMB_ROOT>/<dataset>/<model>/{passages,queries}.npy`` plus a
    ``{passages,queries}_ids.json`` row-id sidecar so embedding rows map back to
    passage / query ids;
  * skip-if-cached: an existing ``.npy`` is left untouched unless ``--force``;
  * fp16 storage to halve disk for the large passage matrices.

Embeddings are real model outputs. This script measures nothing about Compass
and writes no result number; it only produces the inputs the experiments read.
All randomness (none is needed for deterministic encoders) would seed from
``config.GLOBAL_SEED``. Smoke runs do not call this script: they embed a tiny
in-memory subset on the fly and never persist under ``config.EMB_ROOT``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from experiments import config


# --------------------------------------------------------------------------- guards
def _maybe_tqdm(iterable: Iterable, total: Optional[int], desc: str):
    """Wrap ``iterable`` in tqdm when available; otherwise return it unchanged."""
    try:
        from tqdm import tqdm  # noqa: F401
    except Exception:
        return iterable
    from tqdm import tqdm
    return tqdm(iterable, total=total, desc=desc)


class _Encoder:
    """Lazy text encoder backed by FlagEmbedding or sentence-transformers.

    The heavy model is loaded only on first :meth:`encode`, so constructing the
    encoder (and importing this module) never imports torch. The preferred
    backend is FlagEmbedding's ``BGEM3``/``FlagModel`` for BGE; sentence-
    transformers is the fallback for any model with an ``hf`` id. A clear error
    is raised when neither backend is installed or the model has no local path.
    """

    def __init__(self, model_key: str, batch_size: int = 256,
                 fp16: bool = True, device: Optional[str] = None,
                 normalize: bool = True) -> None:
        if model_key not in config.EMBED_MODELS:
            raise KeyError(
                f"unknown embedding model {model_key!r}; valid models are "
                f"{sorted(config.EMBED_MODELS)}"
            )
        self.model_key = model_key
        self.spec = config.EMBED_MODELS[model_key]
        self.batch_size = int(batch_size)
        self.fp16 = bool(fp16)
        self.device = device
        self.normalize = bool(normalize)
        self._backend = None
        self._model = None

    # -------------------------------------------------------------- backend load
    def _load(self) -> None:
        if self._model is not None:
            return
        hf_id = self.spec.get("hf")
        if hf_id is None:
            raise RuntimeError(
                f"embedding model {self.model_key!r} has no local/HF backend "
                f"(spec={self.spec}); API-only models are embedded by a separate "
                "path, not embed_datasets.py."
            )
        # Prefer FlagEmbedding for BGE; fall back to sentence-transformers.
        try:
            from FlagEmbedding import FlagModel
            self._model = FlagModel(
                hf_id,
                query_instruction_for_retrieval=None,
                use_fp16=self.fp16,
            )
            self._backend = "flagembedding"
            return
        except Exception:
            pass
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError(
                "embed_datasets needs FlagEmbedding or sentence-transformers to "
                "encode text. Install one of them on the experiment host. "
                f"Original error: {exc!r}"
            ) from exc
        import torch  # noqa: F401  (only to pick a device)
        dev = self.device
        if dev is None:
            try:
                import torch
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                dev = "cpu"
        self._model = SentenceTransformer(hf_id, device=dev)
        if self.fp16 and dev != "cpu":
            try:
                self._model = self._model.half()
            except Exception:
                pass
        self._backend = "sentence-transformers"

    # -------------------------------------------------------------- encode
    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts to an fp16 ``(n, dim)`` matrix.

        Encoding is batched at ``batch_size`` with a tqdm bar. Output is L2
        normalised when ``normalize`` is set, so inner-product search equals
        cosine, then cast to fp16 to halve storage.
        """
        self._load()
        n = len(texts)
        dim = int(self.spec["dim"])
        out = np.empty((n, dim), dtype=np.float16)
        starts = list(range(0, n, self.batch_size))
        for start in _maybe_tqdm(starts, total=len(starts), desc=f"encode[{self.model_key}]"):
            end = min(start + self.batch_size, n)
            batch = texts[start:end]
            if self._backend == "flagembedding":
                vecs = self._model.encode(batch, batch_size=self.batch_size)
                vecs = np.asarray(vecs, dtype=np.float32)
            else:
                vecs = self._model.encode(
                    batch, batch_size=self.batch_size,
                    convert_to_numpy=True, normalize_embeddings=False,
                    show_progress_bar=False,
                )
                vecs = np.asarray(vecs, dtype=np.float32)
            if self.normalize:
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                vecs = vecs / np.clip(norms, 1e-12, None)
            out[start:end] = vecs.astype(np.float16)
        return out


# --------------------------------------------------------------------------- io
def _out_dir(dataset: str, model_key: str) -> Path:
    return config.EMB_ROOT / dataset / model_key


def _persist(matrix: np.ndarray, ids: list, out_dir: Path, kind: str) -> Path:
    """Write ``<kind>.npy`` + ``<kind>_ids.json`` atomically-ish under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_path = out_dir / f"{kind}.npy"
    ids_path = out_dir / f"{kind}_ids.json"
    tmp = npy_path.with_suffix(".npy.tmp")
    # np.save appends ".npy" when given a path that lacks it (would write
    # "<kind>.npy.tmp.npy" and break the rename); writing to an open handle
    # disables that auto-suffix so the temp path is exactly what we rename.
    with open(tmp, "wb") as fh:
        np.save(fh, matrix)
    tmp.replace(npy_path)
    with ids_path.open("w") as fh:
        json.dump([str(i) for i in ids], fh)
    return npy_path


def _embed_kind(encoder: _Encoder, data: dict, kind: str, out_dir: Path,
                force: bool) -> dict:
    """Embed and persist one ``kind`` (passages / queries); skip if cached."""
    npy_path = out_dir / f"{kind}.npy"
    if npy_path.exists() and not force:
        arr = np.load(npy_path, mmap_mode="r")
        return {"kind": kind, "path": str(npy_path), "skipped": True,
                "shape": list(arr.shape)}
    source = data[kind] if kind in data else data["passages" if kind == "passages" else "queries"]
    ids = list(source.keys())
    texts = [source[i] for i in ids]
    if not texts:
        return {"kind": kind, "path": str(npy_path), "skipped": True, "shape": [0]}
    matrix = encoder.encode(texts)
    path = _persist(matrix, ids, out_dir, kind)
    return {"kind": kind, "path": str(path), "skipped": False,
            "shape": list(matrix.shape), "backend": encoder._backend}


# --------------------------------------------------------------------------- cli
def _parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Embed a dataset with a Compass embedding model and persist "
                    ".npy matrices under config.EMB_ROOT (skip-if-cached).")
    p.add_argument("--dataset", required=True, choices=sorted(config.DATASETS),
                   help="dataset name to embed")
    p.add_argument("--model", default="bge-large", choices=sorted(config.EMBED_MODELS),
                   help="embedding model key (default bge-large)")
    p.add_argument("--subset", default=None,
                   help="BEIR subset name (ignored for non-BEIR datasets)")
    p.add_argument("--split", default="test", help="query split to load")
    p.add_argument("--kinds", nargs="+", default=["passages", "queries"],
                   choices=["passages", "queries"],
                   help="which matrices to produce")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default=None, help="torch device override")
    p.add_argument("--fp16", dest="fp16", action="store_true", default=True)
    p.add_argument("--no-fp16", dest="fp16", action="store_false")
    p.add_argument("--force", action="store_true",
                   help="re-embed even if cached .npy already exists")
    p.add_argument("--manifest", action="store_true",
                   help="print the plan + paths and exit without encoding")
    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = _parse_args(argv)
    out_dir = _out_dir(args.dataset, args.model)

    plan = {
        "dataset": args.dataset,
        "model": args.model,
        "subset": args.subset,
        "kinds": args.kinds,
        "out_dir": str(out_dir),
        "batch_size": args.batch_size,
        "fp16": bool(args.fp16),
        "emb_root": str(config.EMB_ROOT),
        "produces_results": False,
    }
    if args.manifest:
        print(json.dumps(plan, indent=2))
        return 0

    config.ensure_dirs()
    from experiments.datasets.loaders import load_dataset  # lazy: pulls guarded deps

    data = load_dataset(args.dataset, subset=args.subset, split=args.split)
    encoder = _Encoder(args.model, batch_size=args.batch_size,
                       fp16=args.fp16, device=args.device)

    reports = []
    for kind in args.kinds:
        reports.append(_embed_kind(encoder, data, kind, out_dir, force=args.force))

    print(json.dumps({"plan": plan, "reports": reports}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

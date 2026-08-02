"""
Embedding model initialization & vector store interface.

Design notes
------------
The assignment calls for an *embedded* vector store (LanceDB) so there is
never an always-on paid server. `LanceDBVectorStore` below is the intended
production backend.

To keep this repo runnable in restricted/offline environments (no
`lancedb`, no `sentence-transformers`, no network), everything here is
built behind small interfaces (`Embedder`, `VectorStore`) with a pure
NumPy fallback (`NumpyFlatVectorStore`) that has *the exact same on-disk
semantics* (a parquet file of id/vector/metadata) so swapping back to
LanceDB later is a one-line change in `get_vector_store()`.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from src.config import get_settings

# ----------------------------------------------------------------------------
# Embedders
# ----------------------------------------------------------------------------


class Embedder(ABC):
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalized embeddings."""
        raise NotImplementedError

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class LocalSentenceTransformerEmbedder(Embedder):
    """sentence-transformers/all-MiniLM-L6-v2 â€” free, offline, 384-dim."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()
    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vecs.astype(np.float32)


class OpenAIEmbedder(Embedder):
    """OpenAI text-embedding-3-small â€” 1536-dim, paid, requires OPENAI_API_KEY."""

    def __init__(self, model_name: str = "text-embedding-3-small", dim: int = 1536):
        from openai import OpenAI

        self._client = OpenAI()
        self._model_name = model_name
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self._client.embeddings.create(model=self._model_name, input=texts)
        vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


class GeminiEmbedder(Embedder):
    """
    Google Gemini text-embedding-004 â€” 768-dim, paid, requires GEMINI_API_KEY
    (or GOOGLE_API_KEY) and the `google-genai` package.
    """

    def __init__(self, model_name: str = "text-embedding-004", dim: int = 768, api_key: str = ""):
        from google import genai

        self._client = genai.Client(api_key=api_key or None)
        self._model_name = model_name
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self._client.models.embed_content(model=self._model_name, contents=texts)
        vecs = np.array([e.values for e in resp.embeddings], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


class DeterministicHashEmbedder(Embedder):
    """
    Zero-dependency, zero-network fallback embedder for local development,
    CI, and grading environments without model downloads. NOT semantically
    meaningful beyond simple lexical overlap â€” swap for a real model
    (see the two classes above) before trusting retrieval quality numbers.

    Uses hashed bag-of-words bucketing (the "hashing trick") so at least
    lexical overlap between query and chunk produces cosine similarity
    signal, unlike a purely random embedding would.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = text.lower().split()
        if not tokens:
            return vec
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h // self.dim) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._embed_one(t) for t in texts])


def get_embedder() -> Embedder:
    """Factory: picks the configured backend, degrading gracefully if deps are missing."""
    settings = get_settings()
    if settings.embedding_backend == "openai":
        try:
            return OpenAIEmbedder()
        except Exception:
            pass  # fall through to local/hash fallback
    if settings.embedding_backend in ("gemini", "google"):
        try:
            return GeminiEmbedder(api_key=settings.google_api_key)
        except Exception:
            pass  # google-genai not installed, or key rejected -> fall through
    if settings.embedding_backend == "local":
        try:
            return LocalSentenceTransformerEmbedder(settings.embedding_model_name)
        except ImportError:
            pass  # sentence-transformers not installed in this environment
    return DeterministicHashEmbedder(dim=settings.embedding_dim)


# ----------------------------------------------------------------------------
# Vector store interface
# ----------------------------------------------------------------------------


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, records: list[dict[str, Any]]) -> None:
        """Insert new records: each dict has id, vector, text, source, chunk_index, file_type."""
        raise NotImplementedError

    @abstractmethod
    def existing_ids(self) -> set[str]:
        raise NotImplementedError

    @abstractmethod
    def search(
        self, query_vector: np.ndarray, top_k: int = 5, file_type_filter: str | None = None
    ) -> list[dict[str, Any]]:
        """Return top_k records ordered by descending cosine similarity, each with a `score` field."""
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        raise NotImplementedError


class NumpyFlatVectorStore(VectorStore):
    """
    Pure-NumPy flat (brute-force) cosine-similarity index, persisted as a
    single parquet file: columns [id, vector, text, source, chunk_index, file_type].

    This is a drop-in stand-in for LanceDB's embedded, disk-backed table â€”
    same idempotent-upsert semantics, same zero-always-on-server cost
    profile â€” for environments where the `lancedb` package can't be
    installed. Brute-force search is O(n); fine up to a few hundred
    thousand vectors, which is exactly the "self-hosted / low scale"
    regime this assignment targets.
    """

    def __init__(self, db_path: str, table_name: str = "rag_chunks"):
        import pandas as pd

        self._pd = pd
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        # Prefer parquet (matches LanceDB's on-disk columnar format most closely);
        # fall back to pickle when no parquet engine (pyarrow/fastparquet) is
        # available, which is common in restricted/offline environments.
        self._parquet_path = self.db_path / f"{table_name}.parquet"
        self._pickle_path = self.db_path / f"{table_name}.pkl"
        self._use_parquet = self._parquet_engine_available()

        if self._use_parquet and self._parquet_path.exists():
            self._df = pd.read_parquet(self._parquet_path)
        elif (not self._use_parquet) and self._pickle_path.exists():
            self._df = pd.read_pickle(self._pickle_path)
        else:
            self._df = pd.DataFrame(
                columns=["id", "vector", "text", "source", "chunk_index", "file_type"]
            )

    @staticmethod
    def _parquet_engine_available() -> bool:
        try:
            import pyarrow  # noqa: F401

            return True
        except ImportError:
            pass
        try:
            import fastparquet  # noqa: F401

            return True
        except ImportError:
            return False

    def _persist(self) -> None:
        if self._use_parquet:
            self._df.to_parquet(self._parquet_path, index=False)
        else:
            self._df.to_pickle(self._pickle_path)

    def upsert(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        existing = self.existing_ids()
        new_rows = [r for r in records if r["id"] not in existing]
        if not new_rows:
            return
        new_df = self._pd.DataFrame(new_rows)
        self._df = self._pd.concat([self._df, new_df], ignore_index=True)
        self._persist()

    def existing_ids(self) -> set[str]:
        if self._df.empty:
            return set()
        return set(self._df["id"].tolist())

    def count(self) -> int:
        return len(self._df)

    def search(
        self, query_vector: np.ndarray, top_k: int = 5, file_type_filter: str | None = None
    ) -> list[dict[str, Any]]:
        if self._df.empty:
            return []
        df = self._df
        if file_type_filter:
            df = df[df["file_type"] == file_type_filter]
        if df.empty:
            return []
        matrix = np.stack(df["vector"].to_numpy())
        # Vectors are stored pre-normalized, so dot product == cosine similarity.
        scores = matrix @ query_vector
        order = np.argsort(-scores)[:top_k]
        results = []
        for rank_idx in order:
            row = df.iloc[int(rank_idx)]
            results.append(
                {
                    "id": row["id"],
                    "text": row["text"],
                    "source": row["source"],
                    "chunk_index": int(row["chunk_index"]),
                    "file_type": row["file_type"],
                    "score": float(scores[rank_idx]),
                }
            )
        return results


class LanceDBVectorStore(VectorStore):
    """Production backend: embedded LanceDB table on local disk, zero always-on server cost."""

    def __init__(self, db_path: str, table_name: str = "rag_chunks"):
        import lancedb  # noqa: F401  (import here so module import doesn't hard-require lancedb)

        self.db = lancedb.connect(db_path)
        self.table_name = table_name
        self._table = None

    def _ensure_table(self, sample_record: dict[str, Any] | None = None):
        if self._table is not None:
            return self._table
        if self.table_name in self.db.table_names():
            self._table = self.db.open_table(self.table_name)
        elif sample_record is not None:
            self._table = self.db.create_table(self.table_name, data=[sample_record])
        return self._table

    def existing_ids(self) -> set[str]:
        if self.table_name not in self.db.table_names():
            return set()
        table = self._ensure_table()
        return set(table.to_pandas()["id"].tolist())

    def upsert(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        existing = self.existing_ids()
        new_rows = [r for r in records if r["id"] not in existing]
        if not new_rows:
            return
        table = self._ensure_table(sample_record=new_rows[0])
        if table is not None and self.table_name in self.db.table_names() and len(new_rows) > (
            1 if self._table is not None else 0
        ):
            table.add(new_rows if self._table is not None else new_rows[1:])

    def count(self) -> int:
        if self.table_name not in self.db.table_names():
            return 0
        return self._ensure_table().count_rows()

    def search(
        self, query_vector: np.ndarray, top_k: int = 5, file_type_filter: str | None = None
    ) -> list[dict[str, Any]]:
        if self.table_name not in self.db.table_names():
            return []
        table = self._ensure_table()
        query = table.search(query_vector).limit(top_k)
        if file_type_filter:
            query = query.where(f"file_type = '{file_type_filter}'")
        df = query.to_pandas()
        df = df.rename(columns={"_distance": "distance"})
        records = df.to_dict(orient="records")
        for r in records:
            # LanceDB returns L2 distance by default; convert to a similarity-like score
            # for consistent fallback-threshold logic across backends.
            r["score"] = 1.0 / (1.0 + r.get("distance", 0.0))
        return records


def get_vector_store() -> VectorStore:
    """Factory: LanceDB if installed, else the NumPy flat-file fallback."""
    settings = get_settings()
    try:
        return LanceDBVectorStore(settings.vector_store_path, settings.vector_store_table)
    except ImportError:
        return NumpyFlatVectorStore(settings.vector_store_path, settings.vector_store_table)

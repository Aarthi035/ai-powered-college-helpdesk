"""Local retrieval-augmented generation over the college policy knowledge base.

Uses a persistent ChromaDB collection seeded from ``/knowledge_base/*.md``.
Embeddings are computed locally with a deterministic hashing function, so the
index works completely offline (no model download, no API call). If ChromaDB is
unavailable the module transparently falls back to a pure-Python TF-IDF index
(``agents.similarity``), keeping the runtime free of scikit-learn / BLAS.
"""
from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from agents import similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = PROJECT_ROOT / "knowledge_base"
CHROMA_DIR = PROJECT_ROOT / "instance" / "chroma_kb"
COLLECTION_NAME = "policy_kb"
EMBED_DIM = 512


def embed_text(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Deterministic offline embedding: word hashing + character trigrams."""
    vector = [0.0] * dim
    for token in re.findall(r"[a-z0-9]+", (text or "").lower()):
        digest = int(hashlib.md5(token.encode()).hexdigest(), 16)
        vector[digest % dim] += 1.0
        for i in range(len(token) - 2):
            trigram = token[i : i + 3]
            tri_digest = int(hashlib.md5(trigram.encode()).hexdigest(), 16)
            vector[tri_digest % dim] += 0.5
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _chunk_markdown(text: str, source: str, max_chars: int = 700) -> list[dict[str, str]]:
    """Split a markdown document into heading-scoped chunks."""
    chunks: list[dict[str, str]] = []
    heading = source
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        body = "\n".join(buffer).strip()
        if body:
            chunks.append(
                {"text": f"{heading}\n{body}" if heading else body, "source": source, "heading": heading}
            )
        buffer = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if line.startswith("#"):
            flush()
            heading = line.lstrip("# ").strip() or heading
            continue
        buffer.append(line)
        if sum(len(item) + 1 for item in buffer) >= max_chars:
            flush()
    flush()
    return chunks


class PolicyIndex:
    """Policy knowledge base searchable by natural-language query."""

    def __init__(self, kb_dir: Path = KB_DIR) -> None:
        self.chunks: list[dict[str, str]] = []
        for path in sorted(Path(kb_dir).glob("*.md")):
            self.chunks.extend(_chunk_markdown(path.read_text(encoding="utf-8"), path.stem))
        for index, chunk in enumerate(self.chunks):
            chunk["id"] = f"{chunk['source']}-{index}"

        self.backend = "empty"
        self._collection: Any = None
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []
        if self.chunks:
            if not self._build_chroma():
                self._build_tfidf()

    # ---------------------------------------------------------------- backends
    def _build_chroma(self) -> bool:
        try:
            import chromadb
            from chromadb.config import Settings

            CHROMA_DIR.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
            )
            collection = client.get_or_create_collection(
                name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
            )
            if collection.count() != len(self.chunks):
                try:
                    client.delete_collection(COLLECTION_NAME)
                except Exception:
                    pass
                collection = client.get_or_create_collection(
                    name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
                )
                collection.add(
                    ids=[chunk["id"] for chunk in self.chunks],
                    documents=[chunk["text"] for chunk in self.chunks],
                    embeddings=[embed_text(chunk["text"]) for chunk in self.chunks],
                    metadatas=[
                        {"source": chunk["source"], "heading": chunk["heading"]} for chunk in self.chunks
                    ],
                )
            self._collection = collection
            self.backend = "chroma"
            return True
        except Exception:
            self._collection = None
            return False

    def _build_tfidf(self) -> bool:
        """Pure-Python TF-IDF index used when ChromaDB is unavailable."""
        try:
            documents = [chunk["text"] for chunk in self.chunks]
            self._idf = similarity.build_idf(documents)
            self._vectors = [similarity.vectorize(document, self._idf) for document in documents]
            self.backend = "tfidf"
            return True
        except Exception:
            self.backend = "empty"
            return False

    # ------------------------------------------------------------------ search
    def search(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """Return the ``k`` most relevant policy chunks with similarity scores."""
        if not self.chunks or not query:
            return []
        if self._collection is not None:
            return self._search_chroma(query, k)
        if self._vectors:
            return self._search_tfidf(query, k)
        return []

    def _search_chroma(self, query: str, k: int) -> list[dict[str, Any]]:
        result = self._collection.query(
            query_embeddings=[embed_text(query)], n_results=min(k, len(self.chunks))
        )
        hits: list[dict[str, Any]] = []
        for doc, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(
                {
                    "text": doc,
                    "source": meta.get("source"),
                    "heading": meta.get("heading"),
                    "score": round(1.0 - float(distance), 4),
                }
            )
        return hits

    def _search_tfidf(self, query: str, k: int) -> list[dict[str, Any]]:
        query_vector = similarity.vectorize(query, self._idf)
        scored = sorted(
            (
                (index, similarity.cosine_sparse(query_vector, vector))
                for index, vector in enumerate(self._vectors)
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        hits: list[dict[str, Any]] = []
        for index, score in scored[:k]:
            if score <= 0:
                continue
            chunk = self.chunks[index]
            hits.append(
                {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "heading": chunk["heading"],
                    "score": round(float(score), 4),
                }
            )
        return hits


@lru_cache(maxsize=1)
def get_index() -> PolicyIndex:
    """Return the process-wide policy index (built once)."""
    return PolicyIndex()


def reset_index() -> None:
    """Drop the cached index (used by tests after changing the knowledge base)."""
    get_index.cache_clear()


def policy_snippet(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Convenience wrapper used by tools and the evaluation harness."""
    return get_index().search(query, k=k)

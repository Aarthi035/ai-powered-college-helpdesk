"""Pure-Python text similarity helpers.

Deliberately free of scikit-learn / BLAS: on Windows, loading the BLAS OpenMP
runtime alongside ChromaDB's hnswlib runtime makes vector search crash with an
access violation when it runs off the main thread (which is exactly what
LangGraph does for parallel graph nodes). These small pure-Python routines are
fast enough for a few hundred complaints and are safe from any thread.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """
    a an the and or but if then than that this these those of to in on at for with by from
    is are was were be been being am do does did doing have has had having i you he she it we they
    me my your his her its our their as not no so very can could would should will just about into
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens with stopwords removed."""
    return [
        token
        for token in _TOKEN.findall((text or "").lower())
        if token not in STOPWORDS and len(token) > 1
    ]


def term_frequencies(text: str) -> Counter:
    """Unigram + bigram frequency counts for a document."""
    tokens = tokenize(text)
    counts: Counter = Counter(tokens)
    counts.update(f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1))
    return counts


def build_idf(documents: list[str]) -> dict[str, float]:
    """Smoothed inverse document frequency over the corpus."""
    document_frequency: Counter = Counter()
    for document in documents:
        document_frequency.update(set(term_frequencies(document).keys()))
    total = max(len(documents), 1)
    return {
        term: math.log((1 + total) / (1 + frequency)) + 1.0
        for term, frequency in document_frequency.items()
    }


def vectorize(text: str, idf: dict[str, float]) -> dict[str, float]:
    """Log-scaled TF-IDF sparse vector."""
    return {
        term: (1.0 + math.log(count)) * idf.get(term, 1.0)
        for term, count in term_frequencies(text).items()
    }


def cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity between two sparse vectors."""
    if not a or not b:
        return 0.0
    if len(b) < len(a):
        a, b = b, a
    dot = sum(weight * b.get(term, 0.0) for term, weight in a.items())
    norm_a = math.sqrt(sum(weight * weight for weight in a.values()))
    norm_b = math.sqrt(sum(weight * weight for weight in b.values()))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


def cosine_dense(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two dense vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


def rank_similar(query: str, documents: list[str], top_k: int = 3) -> list[tuple[int, float]]:
    """Return ``(index, score)`` for the ``top_k`` most similar documents."""
    if not documents or not query:
        return []
    idf = build_idf(documents)
    query_vector = vectorize(query, idf)
    scored = [
        (index, cosine_sparse(query_vector, vectorize(document, idf)))
        for index, document in enumerate(documents)
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]

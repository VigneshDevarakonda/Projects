"""Vector representations.

The default embedder is TF-IDF: no downloads, no API keys, fully
deterministic. ``EmbeddingModel`` is the extension point — implement
``fit``/``embed`` with a real model (e.g. sentence-transformers or a hosted
embeddings API returning dense lists converted to sparse dicts, or widen the
vector type to ``list[float]``) and pass it to ``HybridIndex``; retrieval,
fusion, answering, and verification do not care which embedder produced the
vectors.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol

from .text import tokenize

SparseVector = dict[str, float]


class EmbeddingModel(Protocol):
    def fit(self, corpus: list[str]) -> None: ...
    def embed(self, text: str) -> SparseVector: ...


def cosine(a: SparseVector, b: SparseVector) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(weight * b.get(term, 0.0) for term, weight in a.items())
    norm_a = math.sqrt(sum(w * w for w in a.values()))
    norm_b = math.sqrt(sum(w * w for w in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class TfidfEmbedder:
    """Sublinear TF, smoothed IDF, L2-normalised sparse vectors."""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}

    def fit(self, corpus: list[str]) -> None:
        df: Counter[str] = Counter()
        for text in corpus:
            df.update(set(tokenize(text)))
        n_docs = max(len(corpus), 1)
        self.idf = {
            term: math.log((1 + n_docs) / (1 + count)) + 1.0
            for term, count in df.items()
        }

    def embed(self, text: str) -> SparseVector:
        counts = Counter(tokenize(text))
        vector = {
            term: (1 + math.log(count)) * self.idf[term]
            for term, count in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(w * w for w in vector.values()))
        if norm == 0:
            return {}
        return {term: weight / norm for term, weight in vector.items()}


class HashingEmbedder:
    """Fixed-width signed hashing embeddings — vocabulary-free alternative.

    Useful as a stand-in showing the same interface works without a fitted
    vocabulary; TF-IDF ranks better on this small corpus, so it stays default.
    """

    def __init__(self, dimensions: int = 512):
        self.dimensions = dimensions

    def fit(self, corpus: list[str]) -> None:  # nothing to fit
        return None

    def embed(self, text: str) -> SparseVector:
        vector: SparseVector = {}
        for token in tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            key = f"h{bucket}"
            vector[key] = vector.get(key, 0.0) + sign
        norm = math.sqrt(sum(w * w for w in vector.values()))
        if norm == 0:
            return {}
        return {key: weight / norm for key, weight in vector.items()}

"""Okapi BM25 keyword scoring over chunk tokens."""

from __future__ import annotations

import math
from collections import Counter

from .text import tokenize


class BM25:
    def __init__(self, corpus: list[str], *, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(text) for text in corpus]
        self.doc_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_length = (
            sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        )
        n_docs = len(corpus)
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        # Robertson-style idf, floored at a small positive value via the +1.
        self.idf = {
            term: math.log(1 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def scores(self, query: str) -> list[float]:
        query_terms = tokenize(query)
        if not query_terms or not self.doc_tokens:
            return [0.0] * len(self.doc_tokens)
        results: list[float] = []
        for freqs, length in zip(self.doc_freqs, self.doc_lengths):
            score = 0.0
            length_norm = 1 - self.b + self.b * (
                length / self.avg_length if self.avg_length else 1.0
            )
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                score += self.idf.get(term, 0.0) * (tf * (self.k1 + 1)) / (
                    tf + self.k1 * length_norm
                )
            results.append(score)
        return results

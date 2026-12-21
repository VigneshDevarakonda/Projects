"""Reciprocal Rank Fusion: combine ranked lists without score calibration.

BM25 scores and cosine similarities live on incomparable scales, so instead
of normalising them (fragile, corpus-dependent) RRF only uses each result's
rank in each list: ``score = sum(1 / (k + rank))`` with k=60 by convention.
"""

from __future__ import annotations


def rank_order(scores: list[float]) -> list[int]:
    """Indices with a positive score, best first; ties broken by index."""
    return sorted(
        (i for i, score in enumerate(scores) if score > 0),
        key=lambda i: (-scores[i], i),
    )


def reciprocal_rank_fusion(
    rankings: list[list[int]], *, k: int = 60
) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + position)
    return fused

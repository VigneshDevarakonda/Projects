"""Persistent hybrid index: BM25 + vector search fused with RRF.

The on-disk format is plain JSON holding the chunks and their metadata.
BM25 statistics and TF-IDF vectors are deterministic functions of the chunk
texts, so they are rebuilt on load rather than stored — the file stays small,
diffable, and impossible to desynchronise from the corpus it describes.
"""

from __future__ import annotations

import json
from pathlib import Path

from .bm25 import BM25
from .embeddings import EmbeddingModel, TfidfEmbedder, cosine
from .fusion import rank_order, reciprocal_rank_fusion
from .models import Chunk, SearchResult

INDEX_VERSION = 1


class HybridIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        *,
        embedder: EmbeddingModel | None = None,
        rrf_k: int = 60,
    ):
        self.chunks = list(chunks)
        self.rrf_k = rrf_k
        texts = [chunk.text for chunk in self.chunks]
        self.bm25 = BM25(texts)
        self.embedder: EmbeddingModel = embedder or TfidfEmbedder()
        self.embedder.fit(texts)
        self.vectors = [self.embedder.embed(text) for text in texts]
        self._by_citation = {chunk.citation_id: chunk for chunk in self.chunks}

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        payload = {
            "version": INDEX_VERSION,
            "rrf_k": self.rrf_k,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "HybridIndex":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"index not found: {path} (run the ingest command first)"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != INDEX_VERSION:
            raise ValueError(f"unsupported index version: {payload.get('version')!r}")
        chunks = [Chunk.from_dict(data) for data in payload["chunks"]]
        return cls(chunks, rrf_k=payload.get("rrf_k", 60))

    # -- lookup ------------------------------------------------------------
    def get_chunk(self, citation_id: str) -> Chunk | None:
        return self._by_citation.get(citation_id)

    def __len__(self) -> int:
        return len(self.chunks)

    # -- search ------------------------------------------------------------
    def search(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0 or not self.chunks:
            return []
        bm25_scores = self.bm25.scores(query)
        query_vector = self.embedder.embed(query)
        vector_scores = [cosine(query_vector, v) for v in self.vectors]

        bm25_ranking = rank_order(bm25_scores)
        vector_ranking = rank_order(vector_scores)
        fused = reciprocal_rank_fusion(
            [bm25_ranking, vector_ranking], k=self.rrf_k
        )
        bm25_ranks = {idx: pos for pos, idx in enumerate(bm25_ranking, start=1)}
        vector_ranks = {idx: pos for pos, idx in enumerate(vector_ranking, start=1)}

        ordered = sorted(fused, key=lambda i: (-fused[i], i))[:top_k]
        return [
            SearchResult(
                chunk=self.chunks[i],
                bm25_score=bm25_scores[i],
                vector_score=vector_scores[i],
                fused_score=fused[i],
                bm25_rank=bm25_ranks.get(i),
                vector_rank=vector_ranks.get(i),
            )
            for i in ordered
        ]

"""A tiny TF-IDF RAG baseline: chunk, retrieve, extract, cite, refuse."""
from __future__ import annotations
import math, re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

STOP = set("the a an is are does do what which how many much long often when where who why can of to in for on with by from at as it its be".split())

def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

@dataclass
class Chunk:
    doc_id: str
    text: str

@dataclass
class Answer:
    answer: str
    citation: str | None
    retrieved: list[str]          # ranked unique doc ids
    refused: bool
    top_score: float

def load_docs(docs_dir: str | Path) -> dict[str, str]:
    docs = {}
    for path in sorted(Path(docs_dir).glob("*.md")):
        docs[path.stem] = path.read_text(encoding="utf-8")
    return docs

def chunk_text(text: str, chunk_size: int = 60, overlap: int = 10) -> list[str]:
    words = text.split()
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    step = max(1, chunk_size - overlap)
    chunks = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), step)]
    return [c for c in chunks if c.strip()] or [text]

class TfidfRag:
    def __init__(self, docs: dict[str, str], chunk_size: int = 60, top_k: int = 3,
                 refuse_threshold: float = 0.08):
        self.top_k = top_k
        self.refuse_threshold = refuse_threshold
        self.chunks: list[Chunk] = []
        for doc_id, text in docs.items():
            for piece in chunk_text(text, chunk_size):
                self.chunks.append(Chunk(doc_id, piece))
        df: Counter[str] = Counter()
        self._tf: list[Counter[str]] = []
        for chunk in self.chunks:
            counts = Counter(_tokens(chunk.text))
            self._tf.append(counts)
            df.update(counts.keys())
        n = max(1, len(self.chunks))
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self._vecs = [self._vectorise(c) for c in self._tf]

    def _vectorise(self, counts: Counter[str]) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self._idf.get(t, 1.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def retrieve(self, question: str) -> list[tuple[Chunk, float]]:
        qvec = self._vectorise(Counter(_tokens(question)))
        scored = []
        for chunk, vec in zip(self.chunks, self._vecs):
            score = sum(qvec[t] * vec.get(t, 0.0) for t in qvec)
            scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:max(self.top_k, 1)]

    def answer(self, question: str) -> Answer:
        hits = self.retrieve(question)
        ranked_docs: list[str] = []
        for chunk, _ in hits:
            if chunk.doc_id not in ranked_docs:
                ranked_docs.append(chunk.doc_id)
        top_chunk, top_score = hits[0] if hits else (None, 0.0)
        if top_chunk is None or top_score < self.refuse_threshold:
            return Answer("I don't know based on the provided documents.", None,
                          ranked_docs, True, round(top_score, 4))
        # Extractive answer: sentence in top chunk with most query-term overlap.
        qterms = set(_tokens(question))
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", top_chunk.text.replace("\n", " ")) if s.strip() and not s.startswith("#")]
        best = max(sentences, key=lambda s: len(qterms & set(_tokens(s)))) if sentences else top_chunk.text
        return Answer(best, top_chunk.doc_id, ranked_docs, False, round(top_score, 4))

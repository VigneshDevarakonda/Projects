"""Core data types shared across ingestion, retrieval, and answering."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    source_path: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """A slice of a document. ``text`` is exactly ``doc.text[char_start:char_end]``."""

    doc_id: str
    title: str
    chunk_index: int
    char_start: int
    char_end: int
    text: str

    @property
    def citation_id(self) -> str:
        return f"{self.doc_id}#chunk_{self.chunk_index}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(**data)


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    bm25_score: float
    vector_score: float
    fused_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None

    def explain(self) -> str:
        return (
            f"[{self.chunk.citation_id}] {self.chunk.title} "
            f"bm25={self.bm25_score:.3f} (rank {self.bm25_rank}) "
            f"vector={self.vector_score:.3f} (rank {self.vector_rank}) "
            f"fused={self.fused_score:.5f}"
        )


@dataclass(frozen=True)
class Claim:
    """One answer sentence plus the exact supporting quote it rests on."""

    text: str
    citation_id: str
    quote: str

    def render(self) -> str:
        return f"{self.text} [{self.citation_id}]"


@dataclass
class Answer:
    question: str
    claims: list[Claim] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str = ""
    results: list[SearchResult] = field(default_factory=list)

    def render(self) -> str:
        if self.refused:
            return (
                "Not in the docs: I could not find enough supporting evidence "
                f"in the indexed documents to answer that. ({self.refusal_reason})"
            )
        return " ".join(claim.render() for claim in self.claims)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "answer": self.render(),
            "claims": [asdict(c) for c in self.claims],
        }

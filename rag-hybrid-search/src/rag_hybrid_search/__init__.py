"""Hybrid-search RAG with verifiable citations, using only the standard library."""

from .answering import Answer, Claim, answer_question
from .index import HybridIndex, SearchResult
from .ingestion import ingest_folder, load_documents
from .verification import VerificationReport, verify_answer, verify_text

__all__ = [
    "Answer",
    "Claim",
    "HybridIndex",
    "SearchResult",
    "VerificationReport",
    "answer_question",
    "ingest_folder",
    "load_documents",
    "verify_answer",
    "verify_text",
]

__version__ = "0.1.0"

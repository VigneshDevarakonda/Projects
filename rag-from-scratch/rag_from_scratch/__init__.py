"""RAG from scratch: every stage hand-built, stdlib only."""
from .loader import Document, load_documents
from .chunker import Chunk, chunk_document
from .embeddings import TfidfEmbedder, tokenize
from .vector_store import VectorStore, cosine_similarity
from .retriever import Retriever
from .answer import compose_answer, REFUSAL

__all__ = ["Document","load_documents","Chunk","chunk_document","TfidfEmbedder",
           "tokenize","VectorStore","cosine_similarity","Retriever","compose_answer","REFUSAL"]

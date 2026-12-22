"""Stage 5 - retriever: wires loader -> chunker -> embedder -> store."""
from .chunker import chunk_document
from .embeddings import TfidfEmbedder
from .vector_store import VectorStore

class Retriever:
    def __init__(self, chunk_size=500, overlap=80):
        self.chunk_size, self.overlap = chunk_size, overlap
        self.embedder = TfidfEmbedder()
        self.store = VectorStore()
        self.chunks = []

    def index(self, documents):
        self.chunks = [c for doc in documents
                       for c in chunk_document(doc, self.chunk_size, self.overlap)]
        vectors = self.embedder.fit_transform([c.text for c in self.chunks])
        self.store = VectorStore()
        for chunk, vec in zip(self.chunks, vectors):
            self.store.add(chunk, vec)
        return len(self.chunks)

    def retrieve(self, query, k=4):
        """Return [(chunk, cosine_score), ...] best first."""
        return self.store.search(self.embedder.transform(query), k=k)

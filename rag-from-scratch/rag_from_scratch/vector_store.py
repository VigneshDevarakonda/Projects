"""Stage 4 - vector store: in-memory list + brute-force cosine search.

    cosine(a, b) = (a . b) / (|a| |b|)     in [-1, 1]; 1 = same direction
Vectors are pre-normalised, but we divide by the norms anyway so the store
stays correct for any vector handed to it. Brute force is O(N) per query -
fine for thousands of chunks, and exactly what ANN indexes approximate.
"""
import math

def cosine_similarity(a, b):
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(w * b.get(t, 0.0) for t, w in a.items())
    na = math.sqrt(sum(w * w for w in a.values()))
    nb = math.sqrt(sum(w * w for w in b.values()))
    return dot / (na * nb) if na and nb else 0.0

class VectorStore:
    def __init__(self):
        self._items = []  # (chunk, vector)

    def add(self, chunk, vector):
        self._items.append((chunk, vector))

    def __len__(self):
        return len(self._items)

    def search(self, query_vector, k=4):
        scored = [(cosine_similarity(query_vector, vec), chunk)
                  for chunk, vec in self._items]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [(chunk, score) for score, chunk in scored[:k]]

"""Stage 2 - chunker: sliding window with overlap, snapped to word boundaries.

Overlap exists so an idea that straddles a boundary still appears whole in
at least one chunk. Offsets are kept so citations can point back to source.
"""
from dataclasses import dataclass

@dataclass
class Chunk:
    chunk_id: str    # "<doc_id>#chunk<n>" - the citation handle
    doc_id: str
    text: str
    start: int
    end: int

def chunk_text(text, size=500, overlap=80):
    """Yield (start, end, piece) windows of ~size chars, stepping size-overlap."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need 0 <= overlap < size")
    text = text.strip()
    if not text:
        return
    start, n = 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:  # snap back to last whitespace so we don't split a word
            cut = text.rfind(" ", start + size // 2, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            yield start, end, piece
        if end >= n:
            break
        start = max(end - overlap, start + 1)

def chunk_document(doc, size=500, overlap=80):
    return [Chunk(chunk_id=f"{doc.doc_id}#chunk{i}", doc_id=doc.doc_id,
                  text=piece, start=s, end=e)
            for i, (s, e, piece) in enumerate(chunk_text(doc.text, size, overlap))]

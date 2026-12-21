"""Overlapping character-window chunking with exact source offsets."""

from __future__ import annotations

from .models import Chunk, Document


def chunk_document(
    document: Document, *, chunk_size: int = 600, overlap: int = 120
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = document.text
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        # Skip leading whitespace so offsets point at real content.
        while start < len(text) and text[start].isspace():
            start += 1
        if start >= len(text):
            break

        end = min(start + chunk_size, len(text))
        if end < len(text):
            end = _snap_to_boundary(text, start, end)

        # Trim trailing whitespace, keeping text == source[start:end].
        trimmed_end = end
        while trimmed_end > start and text[trimmed_end - 1].isspace():
            trimmed_end -= 1

        if trimmed_end > start:
            chunks.append(
                Chunk(
                    doc_id=document.doc_id,
                    title=document.title,
                    chunk_index=len(chunks),
                    char_start=start,
                    char_end=trimmed_end,
                    text=text[start:trimmed_end],
                )
            )

        if end >= len(text):
            break
        # Step back by `overlap`, then forward to a word boundary so the
        # next chunk does not start mid-word. Always make progress.
        next_start = max(end - overlap, start + 1)
        while next_start < len(text) and not text[next_start - 1].isspace():
            next_start += 1
        start = max(next_start, start + 1)

    return chunks


def _snap_to_boundary(text: str, start: int, end: int) -> int:
    """Prefer paragraph, then sentence, then word boundaries in the back half."""
    floor = start + (end - start) // 2
    for separator in ("\n\n", ". ", "\n", " "):
        pos = text.rfind(separator, floor, end)
        if pos != -1:
            return pos + len(separator)
    return end

"""Load .md/.txt documents from a folder and chunk them."""

from __future__ import annotations

import re
from pathlib import Path

from .chunking import chunk_document
from .models import Chunk, Document

SUPPORTED_SUFFIXES = {".md", ".txt"}


def slugify(stem: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    return slug or "document"


def _title_for(path: Path, text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
        if stripped:
            break
    return path.stem.replace("-", " ").replace("_", " ").title()


def load_documents(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"document folder not found: {folder}")

    documents: list[Document] = []
    seen_ids: dict[str, int] = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            continue
        doc_id = slugify(path.stem)
        # Keep ids unique (and therefore citations unambiguous) on collisions.
        seen_ids[doc_id] = seen_ids.get(doc_id, 0) + 1
        if seen_ids[doc_id] > 1:
            doc_id = f"{doc_id}-{seen_ids[doc_id]}"
        documents.append(
            Document(
                doc_id=doc_id,
                title=_title_for(path, text),
                source_path=str(path),
                text=text,
            )
        )
    if not documents:
        raise ValueError(f"no .md/.txt documents found under {folder}")
    return documents


def ingest_folder(
    folder: str | Path, *, chunk_size: int = 600, overlap: int = 120
) -> tuple[list[Document], list[Chunk]]:
    documents = load_documents(folder)
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(document, chunk_size=chunk_size, overlap=overlap)
        )
    return documents, chunks

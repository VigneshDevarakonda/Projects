"""Stage 1 - document loader: read .txt/.md files from a folder."""
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Document:
    doc_id: str      # file stem, used in citations
    path: str
    title: str
    text: str

def load_documents(folder):
    """Load every .txt/.md file under *folder* (sorted, recursive)."""
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"No such folder: {folder}")
    docs = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".txt", ".md") or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        title = text.splitlines()[0].lstrip("# ").strip() or path.stem
        docs.append(Document(doc_id=path.stem, path=str(path), title=title, text=text))
    return docs

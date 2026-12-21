"""Offline end-to-end demo: ingest -> search -> ask -> verify -> refuse.

Run from the project root:  python3 scripts/demo.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag_hybrid_search import HybridIndex, answer_question, ingest_folder  # noqa: E402
from rag_hybrid_search.verification import verify_answer, verify_text  # noqa: E402


def main() -> int:
    documents, chunks = ingest_folder(ROOT / "sample_docs")
    print(f"Ingested {len(documents)} documents -> {len(chunks)} chunks")

    with tempfile.TemporaryDirectory() as tmp:
        index_path = Path(tmp) / "index.json"
        HybridIndex(chunks).save(index_path)
        index = HybridIndex.load(index_path)  # prove persistence round-trips
        print(f"Index persisted and reloaded from {index_path.name}\n")

        query = "severity one incident acknowledgement time"
        print(f"Search: {query!r}")
        for result in index.search(query, top_k=3):
            print(f"  {result.explain()}")

        question = "How quickly must the on-call engineer acknowledge a severity one incident?"
        print(f"\nAsk: {question}")
        answer = answer_question(index, question)
        print(f"  {answer.render()}")
        print(f"  {verify_answer(index, answer).render().splitlines()[-1]}")

        print("\nTamper check: same claim, citation swapped to another chunk")
        tampered = answer.render().replace(
            f"[{answer.claims[0].citation_id}]", "[product-faq#chunk_0]", 1
        )
        print(f"  {verify_text(index, tampered).render()}")

        off_corpus = "How do I bake a sourdough loaf at home?"
        print(f"\nAsk (out of corpus): {off_corpus}")
        print(f"  {answer_question(index, off_corpus).render()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

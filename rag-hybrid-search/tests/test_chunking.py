import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rag_hybrid_search.chunking import chunk_document
from rag_hybrid_search.models import Document


def make_doc(text: str) -> Document:
    return Document(doc_id="doc", title="Doc", source_path="doc.md", text=text)


class ChunkingTests(unittest.TestCase):
    def test_offsets_reproduce_chunk_text(self):
        text = ("Alpha paragraph with several words in it. " * 10) + "\n\n" + (
            "Beta paragraph follows with different content here. " * 10
        )
        doc = make_doc(text)
        chunks = chunk_document(doc, chunk_size=200, overlap=50)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(text[chunk.char_start : chunk.char_end], chunk.text)
            self.assertEqual(chunk.doc_id, "doc")
            self.assertEqual(chunk.title, "Doc")

    def test_chunk_indices_and_citation_ids(self):
        doc = make_doc("word " * 300)
        chunks = chunk_document(doc, chunk_size=200, overlap=40)
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))
        self.assertEqual(chunks[1].citation_id, "doc#chunk_1")

    def test_overlap_shares_content_between_neighbours(self):
        doc = make_doc(" ".join(f"token{i}" for i in range(200)))
        chunks = chunk_document(doc, chunk_size=200, overlap=60)
        self.assertGreater(len(chunks), 1)
        self.assertLess(chunks[1].char_start, chunks[0].char_end)

    def test_short_document_is_one_chunk(self):
        chunks = chunk_document(make_doc("Just one short line."))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "Just one short line.")

    def test_invalid_parameters_raise(self):
        with self.assertRaises(ValueError):
            chunk_document(make_doc("text"), chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_document(make_doc("text"), chunk_size=100, overlap=100)


if __name__ == "__main__":
    unittest.main()

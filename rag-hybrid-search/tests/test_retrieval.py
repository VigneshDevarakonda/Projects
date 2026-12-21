import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rag_hybrid_search.bm25 import BM25
from rag_hybrid_search.embeddings import HashingEmbedder, TfidfEmbedder, cosine
from rag_hybrid_search.fusion import reciprocal_rank_fusion
from rag_hybrid_search.index import HybridIndex
from rag_hybrid_search.models import Chunk


def chunk(doc_id: str, index: int, text: str) -> Chunk:
    return Chunk(
        doc_id=doc_id,
        title=doc_id.title(),
        chunk_index=index,
        char_start=0,
        char_end=len(text),
        text=text,
    )


CORPUS = [
    chunk("leave", 0, "Employees receive 25 days of paid annual leave each year."),
    chunk("incidents", 0, "Acknowledge a severity one incident within fifteen minutes."),
    chunk("pricing", 0, "The Growth plan costs 12 dollars per user per month."),
    chunk("security", 0, "Multi-factor authentication is required for every account."),
]


class BM25Tests(unittest.TestCase):
    def test_relevant_document_scores_highest(self):
        bm25 = BM25([c.text for c in CORPUS])
        scores = bm25.scores("annual leave days")
        self.assertEqual(max(range(len(scores)), key=lambda i: scores[i]), 0)
        self.assertGreater(scores[0], 0)

    def test_unseen_terms_score_zero(self):
        bm25 = BM25([c.text for c in CORPUS])
        self.assertEqual(bm25.scores("sourdough baking"), [0.0] * len(CORPUS))


class VectorTests(unittest.TestCase):
    def test_tfidf_cosine_ranks_matching_text_first(self):
        embedder = TfidfEmbedder()
        embedder.fit([c.text for c in CORPUS])
        query = embedder.embed("incident acknowledgement minutes")
        sims = [cosine(query, embedder.embed(c.text)) for c in CORPUS]
        self.assertEqual(max(range(len(sims)), key=lambda i: sims[i]), 1)

    def test_hashing_embedder_is_deterministic(self):
        embedder = HashingEmbedder(dimensions=128)
        self.assertEqual(embedder.embed("hello world"), embedder.embed("hello world"))
        self.assertAlmostEqual(
            cosine(embedder.embed("hello world"), embedder.embed("hello world")), 1.0
        )


class FusionTests(unittest.TestCase):
    def test_rrf_rewards_agreement_across_lists(self):
        fused = reciprocal_rank_fusion([[0, 1, 2], [1, 0, 3]], k=60)
        # 0 and 1 appear near the top of both lists; 3 appears once, last.
        self.assertGreater(fused[0], fused[2])
        self.assertGreater(fused[1], fused[3])
        self.assertAlmostEqual(fused[0], 1 / 61 + 1 / 62)


class HybridIndexTests(unittest.TestCase):
    def test_search_exposes_all_scores_and_ranks(self):
        index = HybridIndex(CORPUS)
        results = index.search("annual leave", top_k=2)
        self.assertEqual(results[0].chunk.doc_id, "leave")
        top = results[0]
        self.assertGreater(top.bm25_score, 0)
        self.assertGreater(top.vector_score, 0)
        self.assertGreater(top.fused_score, 0)
        self.assertEqual(top.bm25_rank, 1)

    def test_search_with_no_overlap_returns_nothing(self):
        index = HybridIndex(CORPUS)
        self.assertEqual(index.search("sourdough baking recipe"), [])

    def test_index_persistence_round_trip(self):
        index = HybridIndex(CORPUS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            index.save(path)
            loaded = HybridIndex.load(path)
        self.assertEqual(len(loaded), len(CORPUS))
        self.assertEqual(
            loaded.search("annual leave")[0].chunk.citation_id,
            index.search("annual leave")[0].chunk.citation_id,
        )
        self.assertIsNotNone(loaded.get_chunk("leave#chunk_0"))
        self.assertIsNone(loaded.get_chunk("leave#chunk_99"))


if __name__ == "__main__":
    unittest.main()

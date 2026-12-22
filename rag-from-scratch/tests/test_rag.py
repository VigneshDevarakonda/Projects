import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_from_scratch import (load_documents, chunk_document, TfidfEmbedder,
    cosine_similarity, Retriever, compose_answer, REFUSAL)
from rag_from_scratch.chunker import chunk_text
from rag_from_scratch.loader import Document

SAMPLE = Path(__file__).parent.parent / "sample_docs"

class TestChunking(unittest.TestCase):
    def test_overlap_and_coverage(self):
        text = " ".join(f"word{i}" for i in range(300))
        chunks = list(chunk_text(text, size=200, overlap=50))
        self.assertGreater(len(chunks), 3)
        for (s1, e1, _), (s2, e2, _) in zip(chunks, chunks[1:]):
            self.assertLess(s2, e1)          # windows overlap
            self.assertGreater(s2, s1)       # and still advance
        self.assertIn("word0", chunks[0][2])
        self.assertIn("word299", chunks[-1][2])

    def test_short_text_single_chunk_and_ids(self):
        doc = Document("demo", "demo.md", "Demo", "A short document about rockets landing.")
        chunks = chunk_document(doc)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, "demo#chunk0")

    def test_bad_params(self):
        with self.assertRaises(ValueError):
            list(chunk_text("hello world", size=10, overlap=10))

class TestTfidfAndCosine(unittest.TestCase):
    def test_rare_term_weighs_more(self):
        emb = TfidfEmbedder().fit(["rocket rocket rocket fuel",
                                   "rocket fuel", "rocket ocean"])
        self.assertGreater(emb.idf["ocean"], emb.idf["rocket"])

    def test_vectors_normalised(self):
        emb = TfidfEmbedder()
        vec = emb.fit_transform(["agents use tools and memory"])[0]
        self.assertAlmostEqual(sum(w*w for w in vec.values()), 1.0, places=6)

    def test_cosine(self):
        self.assertAlmostEqual(cosine_similarity({"a": 1.0}, {"a": 1.0}), 1.0)
        self.assertEqual(cosine_similarity({"a": 1.0}, {"b": 1.0}), 0.0)
        self.assertEqual(cosine_similarity({}, {"a": 1.0}), 0.0)
        self.assertGreater(cosine_similarity({"a": 2.0, "b": 1.0}, {"a": 1.0}),
                           cosine_similarity({"a": 1.0, "b": 2.0}, {"a": 1.0}))

class TestRetrievalAndAnswer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever()
        cls.retriever.index(load_documents(SAMPLE))

    def test_retrieval_relevance(self):
        results = self.retriever.retrieve("how does cosine similarity compare vectors?", k=3)
        self.assertTrue(results)
        self.assertEqual(results[0][0].doc_id, "embeddings-and-vector-search")
        scores = [s for _, s in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_answer_has_citations(self):
        q = "Why does retrieval augmented generation reduce hallucination?"
        answer = compose_answer(q, self.retriever.retrieve(q))
        self.assertIn("[retrieval-augmented-generation#chunk", answer)
        self.assertNotEqual(answer, REFUSAL)

    def test_out_of_corpus_refusal(self):
        q = "What is the capital of France and its population?"
        answer = compose_answer(q, self.retriever.retrieve(q))
        self.assertEqual(answer, REFUSAL)

if __name__ == "__main__":
    unittest.main()

import json, tempfile, unittest
from pathlib import Path
from rag_evals import metrics
from rag_evals.harness import Config, compare, evaluate, load_questions, render_markdown, write_report
from rag_evals.rag import TfidfRag, chunk_text, load_docs

class TestMetrics(unittest.TestCase):
    def test_exact_match_normalises(self):
        self.assertEqual(metrics.exact_match("Port 7411.", "port 7411"), 1.0)
        self.assertEqual(metrics.exact_match("port 1", "port 2"), 0.0)
    def test_token_f1(self):
        self.assertEqual(metrics.token_f1("a b c", "a b c"), 1.0)
        self.assertEqual(metrics.token_f1("x y", "a b"), 0.0)
        self.assertAlmostEqual(metrics.token_f1("a b", "a b c d"), 2/3, places=6)
        self.assertEqual(metrics.token_f1("", ""), 1.0)
    def test_retrieval_metrics(self):
        r = ["b", "a", "c"]
        self.assertEqual(metrics.recall_at_k(r, "a", 1), 0.0)
        self.assertEqual(metrics.recall_at_k(r, "a", 2), 1.0)
        self.assertEqual(metrics.reciprocal_rank(r, "a"), 0.5)
        self.assertEqual(metrics.reciprocal_rank(r, "z"), 0.0)
        self.assertEqual(metrics.reciprocal_rank(r, None), 0.0)
    def test_citation_and_refusal(self):
        self.assertEqual(metrics.citation_accuracy("a", "a"), 1.0)
        self.assertEqual(metrics.citation_accuracy(None, "a"), 0.0)
        self.assertEqual(metrics.refusal_correct(True, False), 1.0)
        self.assertEqual(metrics.refusal_correct(True, True), 0.0)

class TestRag(unittest.TestCase):
    def test_chunking(self):
        chunks = chunk_text(" ".join(str(i) for i in range(100)), 30, 10)
        self.assertGreater(len(chunks), 3)
        with self.assertRaises(ValueError):
            chunk_text("x", 0)
    def test_answer_and_refusal(self):
        rag = TfidfRag(load_docs(Path(__file__).parent.parent / "data/docs"))
        ans = rag.answer("Which port does the AuroraDB coordinator listen on?")
        self.assertFalse(ans.refused); self.assertEqual(ans.citation, "aurora-db")
        self.assertIn("7411", ans.answer)
        self.assertTrue(rag.answer("What is the capital of Mars colony nine?").refused)

class TestHarness(unittest.TestCase):
    def test_dataset_shape(self):
        qs = load_questions()
        self.assertEqual(len(qs), 50)
        self.assertEqual(sum(q["answerable"] for q in qs), 45)
        self.assertEqual(sum(not q["answerable"] for q in qs), 5)
    def test_end_to_end(self):
        report = evaluate(Config())
        s = report["summary"]
        self.assertEqual(s["total"], 50)
        self.assertRegex(s["score"], r"^\d+/50$")
        self.assertGreaterEqual(s["passed"], 40)
        for key in ("exact_match","token_f1","recall_at_k","mrr","citation_accuracy","refusal_accuracy"):
            self.assertTrue(0.0 <= s[key] <= 1.0, key)
        self.assertEqual(len(report["failures"]), 50 - s["passed"])
        self.assertIn("Failure analysis", render_markdown(report))
    def test_write_and_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            md, js = write_report(evaluate(Config()), tmp)
            self.assertTrue(md.exists() and js.exists())
            self.assertEqual(json.loads(js.read_text())["summary"]["total"], 50)
        a, b, table = compare(Config(chunk_size=60, top_k=3), Config(chunk_size=25, top_k=5))
        self.assertIn("Δ (B−A)", table)
        self.assertIn("Fixed by B", table)

if __name__ == "__main__":
    unittest.main()

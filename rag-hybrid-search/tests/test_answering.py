import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rag_hybrid_search import HybridIndex, answer_question, ingest_folder
from rag_hybrid_search.models import Answer, Claim
from rag_hybrid_search.verification import verify_answer, verify_text

ROOT = Path(__file__).resolve().parent.parent


class AnsweringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, chunks = ingest_folder(ROOT / "sample_docs")
        cls.index = HybridIndex(chunks)

    def test_answer_is_grounded_and_cited(self):
        answer = answer_question(
            self.index, "How many days of paid annual leave do employees receive?"
        )
        self.assertFalse(answer.refused)
        self.assertTrue(answer.claims)
        for claim in answer.claims:
            self.assertIn(f"[{claim.citation_id}]", answer.render())
        self.assertTrue(verify_answer(self.index, answer).ok)

    def test_out_of_corpus_question_is_refused(self):
        answer = answer_question(self.index, "How do I bake a sourdough loaf at home?")
        self.assertTrue(answer.refused)
        self.assertIn("Not in the docs", answer.render())
        self.assertEqual(answer.claims, [])

    def test_partially_overlapping_question_is_refused(self):
        # "stock"/"forecast" never appear in the corpus; one generic matching
        # word must not be enough to fabricate an answer.
        answer = answer_question(
            self.index, "What is the company stock price forecast?"
        )
        self.assertTrue(answer.refused)

    def test_tampered_citation_fails_verification(self):
        answer = answer_question(
            self.index,
            "How quickly must the on-call engineer acknowledge a severity one incident?",
        )
        self.assertFalse(answer.refused)
        real = answer.claims[0]
        tampered = Answer(
            question=answer.question,
            claims=[
                Claim(
                    text=real.text,
                    citation_id="product-faq#chunk_0",  # real chunk, wrong source
                    quote=real.quote,
                )
            ],
        )
        report = verify_answer(self.index, tampered)
        self.assertFalse(report.ok)
        self.assertIn("not found", report.checks[0].reason)

    def test_nonexistent_citation_fails_verification(self):
        report = verify_text(
            self.index, "Employees get 25 days of leave. [no-such-doc#chunk_0]"
        )
        self.assertFalse(report.ok)
        self.assertIn("does not exist", report.checks[0].reason)

    def test_rendered_answer_verifies_as_text(self):
        answer = answer_question(self.index, "Is multi-factor authentication required?")
        self.assertFalse(answer.refused)
        self.assertTrue(verify_text(self.index, answer.render()).ok)


if __name__ == "__main__":
    unittest.main()

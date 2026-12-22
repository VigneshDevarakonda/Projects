import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from issue_agent import (Issue, apply_candidate, explore_repo, fix_issue,
                         generate_candidates, load_issue_fixture, plan)
from issue_agent.core import Candidate


class TestPlanner(unittest.TestCase):
    def test_keywords_skip_stopwords(self):
        issue = Issue(1, "average returns wrong result",
                      "The average function should return 20")
        self.assertIn("average", issue.keywords)
        self.assertNotIn("the", issue.keywords)
        self.assertNotIn("should", issue.keywords)

    def test_plan_has_all_phases(self):
        steps = plan(Issue(1, "t", "b"), ["a.py"])
        text = " ".join(steps)
        for phase in ("Perceive", "Explore", "Plan", "Act", "Reflect", "Ship"):
            self.assertIn(phase, text)

    def test_explore_ranks_relevant_file_first(self):
        issue = load_issue_fixture(ROOT / "demo" / "issue.json")
        files = explore_repo(ROOT / "demo" / "buggy_repo", issue.keywords)
        self.assertEqual(files[0], "calculator.py")

    def test_top_candidate_is_off_by_one_fix(self):
        issue = load_issue_fixture(ROOT / "demo" / "issue.json")
        repo = ROOT / "demo" / "buggy_repo"
        cands = generate_candidates(repo, ["calculator.py"], issue.keywords)
        self.assertTrue(cands)
        self.assertIn("len(numbers)", cands[0].new_line)
        self.assertNotIn("+ 1", cands[0].new_line)


class TestDiff(unittest.TestCase):
    def test_unified_diff_generated(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "a.py").write_text("x = len(items) + 1\n")
            cand = Candidate("a.py", "x = len(items) + 1", "x = len(items)",
                             "off-by-one")
            diff = apply_candidate(repo, cand)
            self.assertIn("--- a/a.py", diff)
            self.assertIn("-x = len(items) + 1", diff)
            self.assertIn("+x = len(items)", diff)
            self.assertEqual((repo / "a.py").read_text(), "x = len(items)\n")

    def test_missing_line_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "a.py").write_text("x = 1\n")
            with self.assertRaises(ValueError):
                apply_candidate(repo, Candidate("a.py", "nope", "y", "r"))


class TestLoop(unittest.TestCase):
    def test_demo_fix_end_to_end(self):
        issue = load_issue_fixture(ROOT / "demo" / "issue.json")
        result = fix_issue(issue, ROOT / "demo" / "buggy_repo")
        self.assertTrue(result.success)
        self.assertIn("len(numbers)", result.diff)
        self.assertIn("Closes #42", result.pr_description)
        self.assertGreaterEqual(len(result.attempts), 1)
        self.assertTrue(result.attempts[-1].passed)
        # original repo must be untouched (sandbox isolation)
        original = (ROOT / "demo" / "buggy_repo" / "calculator.py").read_text()
        self.assertIn("len(numbers) + 1", original)

    def test_loop_terminates_without_fix(self):
        # An issue no mutation can fix: loop must stop at max_attempts.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "m.py").write_text("def f():\n    return 'hello'\n")
            (repo / "test_m.py").write_text(
                "import unittest\nfrom m import f\n"
                "class T(unittest.TestCase):\n"
                "    def test_f(self):\n"
                "        self.assertEqual(f(), 'goodbye')\n")
            result = fix_issue(Issue(7, "f returns hello", "f is wrong"),
                               repo, max_attempts=3)
            self.assertFalse(result.success)
            self.assertLessEqual(len(result.attempts), 3)

    def test_already_passing_needs_no_fix(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "m.py").write_text("def f():\n    return 1\n")
            (repo / "test_m.py").write_text(
                "import unittest\nfrom m import f\n"
                "class T(unittest.TestCase):\n"
                "    def test_f(self):\n"
                "        self.assertEqual(f(), 1)\n")
            result = fix_issue(Issue(8, "f broken", "f"), repo)
            self.assertTrue(result.success)
            self.assertEqual(result.attempts, [])


if __name__ == "__main__":
    unittest.main()

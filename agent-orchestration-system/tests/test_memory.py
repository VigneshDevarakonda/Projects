import tempfile
import unittest
from pathlib import Path

from agent_orchestrator import MemoryStore, RunStatus, Supervisor


class TestMemoryPersistence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "memory.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_facts_and_runs_survive_reopen(self):
        store = MemoryStore(self.db)
        store.set_fact("preferred_tone", "concise and direct")
        outcome = Supervisor(store).run("Summarise onboarding risks")
        store.close()

        reopened = MemoryStore(self.db)
        try:
            self.assertEqual(reopened.get_fact("preferred_tone"),
                             "concise and direct")
            run = reopened.get_run(outcome.run_id)
            self.assertEqual(run.status, RunStatus.COMPLETED)
            # Facts written by agents during the run are persisted too.
            self.assertIn("last_research_topic", reopened.list_facts())
        finally:
            reopened.close()

    def test_remembered_preference_is_recalled_in_later_run(self):
        store = MemoryStore(self.db)
        try:
            store.set_fact("preferred_tone", "formal and detailed")
            outcome = Supervisor(store).run("Summarise onboarding risks")
            self.assertIn("formal and detailed", outcome.result)
        finally:
            store.close()

    def test_fact_overwrite_and_missing_key(self):
        store = MemoryStore(self.db)
        try:
            store.set_fact("k", "v1")
            store.set_fact("k", "v2")
            self.assertEqual(store.get_fact("k"), "v2")
            self.assertIsNone(store.get_fact("missing"))
        finally:
            store.close()

    def test_double_decision_on_approval_is_an_error(self):
        store = MemoryStore(self.db)
        try:
            outcome = Supervisor(store).run("Publish the release summary")
            self.assertTrue(outcome.paused)
            store.decide_approval(outcome.pending_approval_id, True)
            with self.assertRaises(ValueError):
                store.decide_approval(outcome.pending_approval_id, True)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()

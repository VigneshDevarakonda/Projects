import tempfile
import unittest
from pathlib import Path

from agent_orchestrator import MemoryStore, RunStatus, Supervisor
from agent_orchestrator.models import AgentResult, StepStatus


class SupervisorTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "memory.db")
        self.store = MemoryStore(self.db)
        self.supervisor = Supervisor(self.store)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()


class TestDelegation(SupervisorTestCase):
    def test_safe_goal_delegates_in_order_and_completes(self):
        outcome = self.supervisor.run("Summarise the risks of onboarding engineers")
        self.assertEqual(outcome.status, RunStatus.COMPLETED)
        steps = self.store.list_steps(outcome.run_id)
        self.assertEqual([s.agent_name for s in steps],
                         ["researcher", "analyst", "writer"])
        self.assertTrue(all(s.status is StepStatus.COMPLETED for s in steps))
        self.assertIn("onboarding", outcome.result.lower())

    def test_trace_records_the_whole_run(self):
        outcome = self.supervisor.run("Summarise onboarding risks")
        events = [e["event"] for e in self.store.list_trace(outcome.run_id)]
        for expected in ("run_created", "plan_created", "step_started",
                         "step_completed", "memory_written", "run_completed"):
            self.assertIn(expected, events)

    def test_empty_goal_rejected(self):
        with self.assertRaises(ValueError):
            self.supervisor.run("   ")

    def test_custom_agent_is_pluggable(self):
        class EchoResearcher:
            name = "echo"
            capabilities = ("research",)

            def run(self, context):
                return AgentResult(output="custom research", confidence=0.95)

        self.supervisor.register_agent(EchoResearcher())
        outcome = self.supervisor.run("Summarise something")
        steps = self.store.list_steps(outcome.run_id)
        self.assertEqual(steps[0].agent_name, "echo")
        self.assertEqual(outcome.status, RunStatus.COMPLETED)


if __name__ == "__main__":
    unittest.main()

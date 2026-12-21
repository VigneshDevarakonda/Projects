import io
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent_orchestrator import MemoryStore, RunStatus, Supervisor
from agent_orchestrator.agents import ResearcherAgent, WriterAgent
from agent_orchestrator.cli import main as cli_main
from agent_orchestrator.models import AgentResult, StepStatus


class FlakyAnalyst:
    name = "analyst"
    capabilities = ("analysis",)

    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def run(self, context):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("transient failure")
        return AgentResult(output="analysis after retries", confidence=0.9)


class SlowAnalyst:
    name = "analyst"
    capabilities = ("analysis",)

    def run(self, context):
        time.sleep(0.3)
        return AgentResult(output="too late", confidence=0.9)


class HitlTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "memory.db")
        self.store = MemoryStore(self.db)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def supervisor_with(self, analyst, **kwargs):
        return Supervisor(
            self.store,
            agents=[ResearcherAgent(), analyst, WriterAgent()],
            **kwargs,
        )


class TestRiskyGate(HitlTestCase):
    def test_risky_goal_pauses_before_final_step_then_approve_resumes(self):
        supervisor = Supervisor(self.store)
        outcome = supervisor.run("Publish a summary of onboarding risks")
        self.assertTrue(outcome.paused)
        steps = self.store.list_steps(outcome.run_id)
        self.assertEqual(steps[-1].status, StepStatus.AWAITING_APPROVAL)
        self.assertIsNone(steps[-1].output)  # writer has not run yet

        resumed = supervisor.decide_and_resume(outcome.pending_approval_id, True)
        self.assertEqual(resumed.status, RunStatus.COMPLETED)
        self.assertIsNotNone(resumed.result)

    def test_reject_aborts_run_and_writer_never_runs(self):
        supervisor = Supervisor(self.store)
        outcome = supervisor.run("Delete the old onboarding summary")
        self.assertTrue(outcome.paused)
        resumed = supervisor.decide_and_resume(outcome.pending_approval_id, False)
        self.assertEqual(resumed.status, RunStatus.REJECTED)
        steps = self.store.list_steps(outcome.run_id)
        self.assertEqual(steps[-1].status, StepStatus.REJECTED)
        self.assertIsNone(steps[-1].output)

    def test_paused_run_survives_restart(self):
        outcome = Supervisor(self.store).run("Publish the summary")
        self.store.close()
        self.store = MemoryStore(self.db)  # simulate a new process
        resumed = Supervisor(self.store).decide_and_resume(
            outcome.pending_approval_id, True
        )
        self.assertEqual(resumed.status, RunStatus.COMPLETED)

    def test_auto_approve_skips_the_pause(self):
        outcome = Supervisor(self.store).run(
            "Publish the summary", auto_approve=True
        )
        self.assertEqual(outcome.status, RunStatus.COMPLETED)


class TestLowConfidenceGate(HitlTestCase):
    def test_uncertain_research_pauses_for_review(self):
        supervisor = Supervisor(self.store)
        outcome = supervisor.run("Summarise the unknown and unverifiable claims")
        self.assertTrue(outcome.paused)
        self.assertIn("confidence", outcome.pause_reason)
        resumed = supervisor.decide_and_resume(outcome.pending_approval_id, True)
        self.assertEqual(resumed.status, RunStatus.COMPLETED)


class TestRetryAndEscalation(HitlTestCase):
    def test_transient_failures_are_retried(self):
        analyst = FlakyAnalyst(failures=2)
        outcome = self.supervisor_with(analyst, max_retries=2).run(
            "Summarise onboarding risks"
        )
        self.assertEqual(outcome.status, RunStatus.COMPLETED)
        self.assertEqual(analyst.calls, 3)

    def test_exhausted_retries_escalate_approve_skips_step(self):
        analyst = FlakyAnalyst(failures=99)
        supervisor = self.supervisor_with(analyst, max_retries=1)
        outcome = supervisor.run("Summarise onboarding risks")
        self.assertTrue(outcome.paused)
        self.assertIn("failed after 2 attempt", outcome.pause_reason)
        resumed = supervisor.decide_and_resume(outcome.pending_approval_id, True)
        self.assertEqual(resumed.status, RunStatus.COMPLETED)
        steps = self.store.list_steps(outcome.run_id)
        self.assertEqual(steps[1].status, StepStatus.SKIPPED)

    def test_exhausted_retries_escalate_reject_aborts(self):
        analyst = FlakyAnalyst(failures=99)
        supervisor = self.supervisor_with(analyst, max_retries=0)
        outcome = supervisor.run("Summarise onboarding risks")
        resumed = supervisor.decide_and_resume(outcome.pending_approval_id, False)
        self.assertEqual(resumed.status, RunStatus.REJECTED)

    def test_slow_agent_times_out_and_escalates(self):
        supervisor = self.supervisor_with(
            SlowAnalyst(), max_retries=0, step_timeout_seconds=0.05
        )
        outcome = supervisor.run("Summarise onboarding risks")
        self.assertTrue(outcome.paused)
        self.assertIn("timeout", outcome.pause_reason.lower())


class TestCli(HitlTestCase):
    def run_cli(self, *argv):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = cli_main(["--db", self.db, *argv])
        return code, buffer.getvalue()

    def test_demo_runs_end_to_end_offline(self):
        code, out = self.run_cli("demo")
        self.assertEqual(code, 0)
        self.assertIn("Paused for human approval", out)
        self.assertIn("preferred_tone", out)
        self.assertIn("completed", out)

    def test_cli_run_pause_then_approve(self):
        code, out = self.run_cli("run", "Publish the release summary")
        self.assertEqual(code, 0)
        self.assertIn("Paused for human approval", out)
        pending = self.store.list_pending_approvals()
        self.assertEqual(len(pending), 1)
        code, out = self.run_cli("approve", str(pending[0].id))
        self.assertEqual(code, 0)
        self.assertIn("completed", out)


if __name__ == "__main__":
    unittest.main()

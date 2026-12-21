"""Specialist agents and the pluggable Agent protocol.

The bundled agents are deterministic and extractive: they need no API key
and no network, so the demo and tests run fully offline and reproducibly.
A real LLM agent only has to satisfy the same ``Agent`` protocol - see
``llm.py`` for an OpenAI-compatible implementation and the README for how
to swap it in.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Protocol, runtime_checkable

from .models import AgentContext, AgentResult

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "into", "is", "it", "me", "of", "on", "or", "our", "please",
    "report", "summary", "that", "the", "their", "this", "to", "us",
    "what", "when", "with", "write", "about", "summarise", "summarize",
    "publish", "create", "make", "produce", "prepare", "give",
}

# Goals containing these words get a low-confidence research step, which is
# how the demo exercises the low-confidence human-review gate offline.
_UNCERTAIN_MARKERS = ("unknown", "unverifiable", "speculative", "rumour", "rumor")


def keywords(text: str, limit: int = 6) -> list[str]:
    words = re.findall(r"[a-z][a-z0-9-]{2,}", text.lower())
    counts = Counter(w for w in words if w not in _STOPWORDS)
    return [word for word, _ in counts.most_common(limit)]


@runtime_checkable
class Agent(Protocol):
    """Anything with a name, capabilities, and run() can be delegated to."""

    name: str
    capabilities: tuple[str, ...]

    def run(self, context: AgentContext) -> AgentResult: ...


class ResearcherAgent:
    name = "researcher"
    capabilities = ("research",)

    def run(self, context: AgentContext) -> AgentResult:
        terms = keywords(context.goal)
        uncertain = any(m in context.goal.lower() for m in _UNCERTAIN_MARKERS)
        lines = [f"Research notes for: {context.goal}"]
        if terms:
            lines.append("Key topics: " + ", ".join(terms))
            for term in terms[:4]:
                lines.append(f"- Finding: '{term}' is central to this goal and "
                             "should be covered explicitly in the final output.")
        else:
            lines.append("- Finding: goal is very short; little to extract.")
        recalled = {
            k: v for k, v in context.facts.items() if not k.startswith("last_")
        }
        if recalled:
            lines.append("Recalled from memory: " + "; ".join(
                f"{k}={v}" for k, v in sorted(recalled.items())
            ))
        if uncertain:
            lines.append("- Caveat: source material is uncertain/unverifiable.")
        return AgentResult(
            output="\n".join(lines),
            confidence=0.45 if uncertain else 0.88,
            facts={
                "last_research_topic": context.goal[:120],
                "last_keywords": ", ".join(terms),
            },
        )


class AnalystAgent:
    name = "analyst"
    capabilities = ("analysis",)

    def run(self, context: AgentContext) -> AgentResult:
        research = context.prior_outputs.get("research", "")
        findings = [ln for ln in research.splitlines() if ln.startswith("- ")]
        lines = ["Analysis:"]
        if findings:
            lines.append(f"- {len(findings)} finding(s) to weigh up.")
            lines.append("- Main trade-off: completeness vs. brevity; "
                         "lead with the strongest finding.")
            lines.append("- Risk: acting on unverified claims; flag caveats "
                         "rather than smoothing them over.")
        else:
            # A skipped/failed research step must not deadlock the run:
            # note the gap and continue at moderate confidence.
            lines.append("- No research output available (step skipped or "
                         "failed); analysis is based on the goal alone.")
            lines.append("- Risk: conclusions are weakly grounded.")
        tone = context.facts.get("preferred_tone")
        if tone:
            lines.append(f"- Apply remembered preference: preferred_tone={tone}.")
        return AgentResult(output="\n".join(lines), confidence=0.82)


class WriterAgent:
    name = "writer"
    capabilities = ("writing",)

    def run(self, context: AgentContext) -> AgentResult:
        tone = context.facts.get("preferred_tone", "clear and concise")
        research = context.prior_outputs.get("research", "(no research output)")
        analysis = context.prior_outputs.get("analysis", "(no analysis output)")
        output = (
            f"# {context.goal}\n\n"
            f"_Tone: {tone} (from memory)._\n\n"
            f"## Findings\n{research}\n\n"
            f"## Analysis\n{analysis}\n\n"
            "## Recommendation\n"
            "Proceed with the strongest finding first, keep caveats visible, "
            "and get a human sign-off before any external or irreversible step."
        )
        return AgentResult(
            output=output,
            confidence=0.9,
            facts={"last_completed_goal": context.goal[:120]},
        )


def default_agents() -> list[Agent]:
    return [ResearcherAgent(), AnalystAgent(), WriterAgent()]

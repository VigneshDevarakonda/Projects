"""Optional real-LLM agent (OpenAI-compatible chat completions API).

Not used by the demo or tests and needs no third-party packages: it talks
HTTP via ``urllib``. It activates only when explicitly constructed, e.g.:

    AGENT_LLM_API_KEY=... AGENT_LLM_MODEL=gpt-4o-mini \
    AGENT_LLM_BASE_URL=https://api.openai.com/v1 \
    PYTHONPATH=src python -m agent_orchestrator --use-llm run "..."

Any provider exposing an OpenAI-compatible ``/chat/completions`` endpoint
works (OpenAI, many local servers such as Ollama/LM Studio with a dummy key).
The API key is read from the environment and never logged or persisted.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .models import AgentContext, AgentResult


class LLMNotConfigured(RuntimeError):
    pass


class OpenAICompatibleAgent:
    """Drop-in replacement for a bundled specialist agent."""

    def __init__(
        self,
        name: str,
        capabilities: tuple[str, ...],
        system_prompt: str,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.name = name
        self.capabilities = capabilities
        self.system_prompt = system_prompt
        self.model = model or os.environ.get("AGENT_LLM_MODEL", "")
        self.base_url = (
            base_url or os.environ.get("AGENT_LLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self._api_key = api_key or os.environ.get("AGENT_LLM_API_KEY", "")
        self.timeout_seconds = timeout_seconds
        if not self.model or not self._api_key:
            raise LLMNotConfigured(
                "Set AGENT_LLM_MODEL and AGENT_LLM_API_KEY to use the LLM agent."
            )

    def run(self, context: AgentContext) -> AgentResult:
        prior = "\n\n".join(
            f"[{cap}]\n{out}" for cap, out in context.prior_outputs.items()
        ) or "(none)"
        facts = "; ".join(f"{k}={v}" for k, v in sorted(context.facts.items())) or "(none)"
        user_prompt = (
            f"Goal: {context.goal}\nTask: {context.task.description}\n"
            f"Remembered facts: {facts}\nPrior step outputs:\n{prior}\n"
            "Respond with the step output only."
        )
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            # Raised as a normal step failure: supervisor retries, then
            # escalates to a human instead of crashing the run.
            raise RuntimeError(f"LLM request failed: {exc}") from exc
        try:
            text = data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError) as exc:
            raise RuntimeError(f"unexpected LLM response shape: {exc}") from exc
        if not text:
            raise RuntimeError("LLM returned an empty response")
        # No calibrated confidence from a chat API; use a neutral value
        # above the default review threshold and let risky-step gating
        # (not a made-up score) protect irreversible actions.
        return AgentResult(output=text, confidence=0.8)


def llm_agents_from_env() -> list[OpenAICompatibleAgent]:
    prompts = {
        "researcher": ("research", "You are a careful research agent. "
                       "List concrete findings and flag uncertainty."),
        "analyst": ("analysis", "You are an analyst. Weigh trade-offs, "
                    "risks, and gaps in the prior findings."),
        "writer": ("writing", "You are a writer. Produce the final, "
                   "well-structured deliverable for the goal."),
    }
    return [
        OpenAICompatibleAgent(name, (capability,), prompt)
        for name, (capability, prompt) in prompts.items()
    ]

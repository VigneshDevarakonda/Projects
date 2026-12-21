"""Citation verification: does the cited chunk actually say that?

Two checks per claim, both necessary:
1. the citation id resolves to a real chunk in the index;
2. the supporting quote (and the claim text itself, for extractive answers)
   appears in that chunk, compared on normalised tokens so line wrapping
   and punctuation do not cause false failures.

A citation pointing at a real chunk that does not contain the quote fails —
that is the tampered/hallucinated-citation case this module exists to catch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .index import HybridIndex
from .models import Answer
from .text import normalize_for_match

_CITATION_RE = re.compile(r"\[([a-z0-9-]+#chunk_\d+)\]")


@dataclass
class ClaimCheck:
    citation_id: str
    ok: bool
    reason: str


@dataclass
class VerificationReport:
    checks: list[ClaimCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(check.ok for check in self.checks)

    @property
    def pass_rate(self) -> float:
        if not self.checks:
            return 0.0
        return sum(check.ok for check in self.checks) / len(self.checks)

    def render(self) -> str:
        if not self.checks:
            return "No citations found to verify."
        lines = [
            f"{'PASS' if c.ok else 'FAIL'} [{c.citation_id}] {c.reason}"
            for c in self.checks
        ]
        lines.append(
            f"Citation verification: {sum(c.ok for c in self.checks)}/"
            f"{len(self.checks)} passed"
        )
        return "\n".join(lines)


def _check_quote(index: HybridIndex, citation_id: str, quote: str) -> ClaimCheck:
    chunk = index.get_chunk(citation_id)
    if chunk is None:
        return ClaimCheck(citation_id, False, "citation does not exist in the index")
    if not quote.strip():
        return ClaimCheck(citation_id, False, "claim has no supporting quote")
    if normalize_for_match(quote) not in normalize_for_match(chunk.text):
        return ClaimCheck(
            citation_id, False, "supporting quote not found in the cited chunk"
        )
    return ClaimCheck(citation_id, True, "quote found verbatim in the cited chunk")


def verify_answer(index: HybridIndex, answer: Answer) -> VerificationReport:
    return VerificationReport(
        checks=[
            _check_quote(index, claim.citation_id, claim.quote)
            for claim in answer.claims
        ]
    )


def verify_claims(
    index: HybridIndex, claims: list[dict]
) -> VerificationReport:
    """Verify claim dicts of the form {text, citation_id, quote} (JSON input)."""
    checks = []
    for claim in claims:
        citation_id = str(claim.get("citation_id", ""))
        quote = str(claim.get("quote") or claim.get("text") or "")
        checks.append(_check_quote(index, citation_id, quote))
    return VerificationReport(checks=checks)


def verify_text(index: HybridIndex, text: str) -> VerificationReport:
    """Verify a rendered answer: each ``claim [doc#chunk_n]`` segment.

    The claim text preceding a citation must appear in the cited chunk —
    the right contract for extractive answers and a strict one for LLM
    output, which is the point.
    """
    checks: list[ClaimCheck] = []
    previous_end = 0
    for match in _CITATION_RE.finditer(text):
        claim_text = text[previous_end : match.start()].strip()
        # Drop any lead-in from a previous sentence boundary artefacts.
        claim_text = claim_text.lstrip(" .")
        checks.append(_check_quote(index, match.group(1), claim_text))
        previous_end = match.end()
    return VerificationReport(checks=checks)

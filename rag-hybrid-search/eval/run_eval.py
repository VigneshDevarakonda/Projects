"""Small labelled evaluation: recall@k, citation verification, refusals.

Run from the project root:  python3 eval/run_eval.py
Exits non-zero if any metric falls below its floor, so it can gate CI.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag_hybrid_search import HybridIndex, answer_question, ingest_folder  # noqa: E402
from rag_hybrid_search.verification import verify_answer  # noqa: E402

TOP_K = 3
FLOORS = {"recall_at_k": 0.9, "citation_pass_rate": 1.0, "refusal_accuracy": 1.0}


def main() -> int:
    cases = json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))
    _, chunks = ingest_folder(ROOT / "sample_docs")
    index = HybridIndex(chunks)

    answerable = [c for c in cases if c["answerable"]]
    unanswerable = [c for c in cases if not c["answerable"]]

    recall_hits = 0
    citation_checks = citation_passes = 0
    for case in answerable:
        results = index.search(case["question"], top_k=TOP_K)
        hit = any(r.chunk.doc_id == case["expected_doc"] for r in results)
        recall_hits += hit
        answer = answer_question(index, case["question"])
        report = verify_answer(index, answer)
        citation_checks += len(report.checks)
        citation_passes += sum(c.ok for c in report.checks)
        status = "hit " if hit else "MISS"
        print(f"[{status}] recall@{TOP_K}  {case['question']}")
        if answer.refused:
            print(f"       WARNING: answerable question was refused ({answer.refusal_reason})")

    refusals = 0
    for case in unanswerable:
        answer = answer_question(index, case["question"])
        refusals += answer.refused
        status = "refused" if answer.refused else "ANSWERED (should refuse)"
        print(f"[{status}] {case['question']}")

    metrics = {
        "recall_at_k": recall_hits / len(answerable) if answerable else 0.0,
        "citation_pass_rate": citation_passes / citation_checks if citation_checks else 0.0,
        "refusal_accuracy": refusals / len(unanswerable) if unanswerable else 0.0,
    }
    print()
    print(f"recall@{TOP_K}:           {metrics['recall_at_k']:.2f} ({recall_hits}/{len(answerable)})")
    print(f"citation pass rate:  {metrics['citation_pass_rate']:.2f} ({citation_passes}/{citation_checks})")
    print(f"refusal accuracy:    {metrics['refusal_accuracy']:.2f} ({refusals}/{len(unanswerable)})")

    failed = [name for name, floor in FLOORS.items() if metrics[name] < floor]
    if failed:
        print(f"\nFAIL: below floor: {', '.join(failed)}")
        return 1
    print("\nAll eval floors met.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

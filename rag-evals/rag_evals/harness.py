"""Evaluation harness: run a RAG system over the dataset, score, report."""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import mean

from . import metrics
from .rag import TfidfRag, load_docs

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = ROOT / "data" / "docs"
DEFAULT_QUESTIONS = ROOT / "data" / "questions.json"
PASS_F1 = 0.5

@dataclass
class Config:
    chunk_size: int = 60
    top_k: int = 3
    refuse_threshold: float = 0.08

    def label(self) -> str:
        return f"chunk={self.chunk_size} top_k={self.top_k} refuse={self.refuse_threshold}"

def load_questions(path: str | Path = DEFAULT_QUESTIONS) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def evaluate(config: Config, docs_dir=DEFAULT_DOCS, questions_path=DEFAULT_QUESTIONS) -> dict:
    docs = load_docs(docs_dir)
    questions = load_questions(questions_path)
    rag = TfidfRag(docs, chunk_size=config.chunk_size, top_k=config.top_k,
                   refuse_threshold=config.refuse_threshold)
    rows = []
    for q in questions:
        ans = rag.answer(q["question"])
        answerable = q["answerable"]
        row = {
            "id": q["id"], "question": q["question"], "answerable": answerable,
            "expected_answer": q["expected_answer"], "expected_source": q["expected_source"],
            "predicted_answer": ans.answer, "citation": ans.citation,
            "retrieved": ans.retrieved, "refused": ans.refused, "top_score": ans.top_score,
            "exact_match": metrics.exact_match(ans.answer, q["expected_answer"]) if answerable else 0.0,
            "token_f1": round(metrics.token_f1(ans.answer, q["expected_answer"]), 4) if answerable else 0.0,
            "recall_at_k": metrics.recall_at_k(ans.retrieved, q["expected_source"], config.top_k) if answerable else 0.0,
            "reciprocal_rank": round(metrics.reciprocal_rank(ans.retrieved, q["expected_source"]), 4) if answerable else 0.0,
            "citation_correct": metrics.citation_accuracy(ans.citation, q["expected_source"]) if answerable else 0.0,
            "refusal_correct": metrics.refusal_correct(ans.refused, answerable),
        }
        if answerable:
            row["passed"] = bool(row["token_f1"] >= PASS_F1 and row["citation_correct"] and not ans.refused)
        else:
            row["passed"] = bool(ans.refused)
        rows.append(row)

    answerable_rows = [r for r in rows if r["answerable"]]
    refusal_rows = [r for r in rows if not r["answerable"]]
    def avg(key, subset):
        return round(mean(r[key] for r in subset), 4) if subset else 0.0
    summary = {
        "config": asdict(config),
        "total": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "score": f"{sum(r['passed'] for r in rows)}/{len(rows)}",
        "exact_match": avg("exact_match", answerable_rows),
        "token_f1": avg("token_f1", answerable_rows),
        "recall_at_k": avg("recall_at_k", answerable_rows),
        "mrr": avg("reciprocal_rank", answerable_rows),
        "citation_accuracy": avg("citation_correct", answerable_rows),
        "refusal_accuracy": avg("refusal_correct", refusal_rows),
        "false_refusals": sum(1 for r in answerable_rows if r["refused"]),
    }
    failures = sorted([r for r in rows if not r["passed"]],
                      key=lambda r: (r["token_f1"], r["reciprocal_rank"]))
    return {"summary": summary, "results": rows, "failures": failures}

def render_markdown(report: dict, title: str = "RAG Evaluation Report") -> str:
    s = report["summary"]
    lines = [f"# {title}", "",
             f"**Score: {s['score']}**  ·  config: chunk_size={s['config']['chunk_size']}, "
             f"top_k={s['config']['top_k']}, refuse_threshold={s['config']['refuse_threshold']}", "",
             "| Metric | Value |", "|---|---|",
             f"| Exact match | {s['exact_match']:.3f} |",
             f"| Token F1 | {s['token_f1']:.3f} |",
             f"| Recall@{s['config']['top_k']} | {s['recall_at_k']:.3f} |",
             f"| MRR | {s['mrr']:.3f} |",
             f"| Citation accuracy | {s['citation_accuracy']:.3f} |",
             f"| Refusal accuracy | {s['refusal_accuracy']:.3f} |",
             f"| False refusals | {s['false_refusals']} |", "",
             "## Failure analysis (worst first)", ""]
    if not report["failures"]:
        lines.append("No failures. 🎉")
    for r in report["failures"]:
        lines += [f"### {r['id']}: {r['question']}",
                  f"- Expected ({r['expected_source']}): {r['expected_answer'] or '(refuse)'}",
                  f"- Got (cited {r['citation']}): {r['predicted_answer']}",
                  f"- F1={r['token_f1']:.3f} RR={r['reciprocal_rank']:.3f} refused={r['refused']} retrieved={r['retrieved']}", ""]
    return "\n".join(lines)

def write_report(report: dict, out_dir: str | Path, stem: str = "report") -> tuple[Path, Path]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    md, js = out / f"{stem}.md", out / f"{stem}.json"
    md.write_text(render_markdown(report), encoding="utf-8")
    js.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return md, js

def compare(config_a: Config, config_b: Config, **kw) -> tuple[dict, dict, str]:
    a, b = evaluate(config_a, **kw), evaluate(config_b, **kw)
    keys = ["passed", "exact_match", "token_f1", "recall_at_k", "mrr",
            "citation_accuracy", "refusal_accuracy", "false_refusals"]
    lines = [f"| Metric | A ({config_a.label()}) | B ({config_b.label()}) | Δ (B−A) |",
             "|---|---|---|---|"]
    for k in keys:
        va, vb = a["summary"][k], b["summary"][k]
        lines.append(f"| {k} | {va} | {vb} | {vb - va:+.4f} |" if isinstance(va, float)
                     else f"| {k} | {va} | {vb} | {vb - va:+d} |")
    a_pass = {r["id"] for r in a["results"] if r["passed"]}
    b_pass = {r["id"] for r in b["results"] if r["passed"]}
    lines += ["", f"Fixed by B: {sorted(b_pass - a_pass) or 'none'}",
              f"Broken by B: {sorted(a_pass - b_pass) or 'none'}"]
    return a, b, "\n".join(lines)

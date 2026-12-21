"""Command line interface: ingest, search, ask, verify."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .answering import answer_question
from .index import HybridIndex
from .ingestion import ingest_folder
from .verification import verify_answer, verify_claims, verify_text


def _add_index_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--index", default="index.json", help="path to the index file (default: index.json)"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-hybrid-search",
        description="Hybrid BM25 + vector search with citation-verified answers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="chunk and index a folder of .md/.txt docs")
    ingest.add_argument("--docs", required=True, help="folder containing documents")
    _add_index_arg(ingest)
    ingest.add_argument("--chunk-size", type=int, default=600)
    ingest.add_argument("--overlap", type=int, default=120)

    search = sub.add_parser("search", help="hybrid search with per-signal scores")
    search.add_argument("query")
    _add_index_arg(search)
    search.add_argument("--top-k", type=int, default=5)

    ask = sub.add_parser("ask", help="grounded extractive answer with citations")
    ask.add_argument("question")
    _add_index_arg(ask)
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument(
        "--output",
        help="also write the answer to this file (.json for structured claims, "
        "anything else for rendered text) so it can be passed to verify",
    )

    verify = sub.add_parser("verify", help="check citations in an answer file")
    _add_index_arg(verify)
    verify.add_argument("--answer-file", required=True)
    return parser


def _cmd_ingest(args: argparse.Namespace) -> int:
    documents, chunks = ingest_folder(
        args.docs, chunk_size=args.chunk_size, overlap=args.overlap
    )
    index = HybridIndex(chunks)
    path = index.save(args.index)
    print(
        f"Ingested {len(documents)} documents -> {len(chunks)} chunks; "
        f"index written to {path}"
    )
    for document in documents:
        count = sum(1 for c in chunks if c.doc_id == document.doc_id)
        print(f"  {document.doc_id}: {document.title} ({count} chunks)")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    index = HybridIndex.load(args.index)
    results = index.search(args.query, top_k=args.top_k)
    if not results:
        print("No matching chunks.")
        return 0
    for result in results:
        print(result.explain())
        snippet = " ".join(result.chunk.text.split())[:200]
        print(f"    {snippet}...")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    index = HybridIndex.load(args.index)
    answer = answer_question(index, args.question, top_k=args.top_k)
    print(answer.render())
    if not answer.refused:
        report = verify_answer(index, answer)
        print(f"\n[{report.render().splitlines()[-1]}]")
    if args.output:
        output = Path(args.output)
        if output.suffix == ".json":
            output.write_text(json.dumps(answer.to_dict(), indent=2), encoding="utf-8")
        else:
            output.write_text(answer.render() + "\n", encoding="utf-8")
        print(f"Answer written to {output}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    index = HybridIndex.load(args.index)
    answer_path = Path(args.answer_file)
    if not answer_path.is_file():
        print(f"answer file not found: {answer_path}", file=sys.stderr)
        return 2
    if answer_path.suffix == ".json":
        payload = json.loads(answer_path.read_text(encoding="utf-8"))
        if payload.get("refused"):
            print("Answer was a refusal; no citations to verify.")
            return 0
        report = verify_claims(index, payload.get("claims", []))
    else:
        report = verify_text(index, answer_path.read_text(encoding="utf-8"))
    print(report.render())
    return 0 if report.ok else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "ingest": _cmd_ingest,
        "search": _cmd_search,
        "ask": _cmd_ask,
        "verify": _cmd_verify,
    }
    try:
        return handlers[args.command](args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

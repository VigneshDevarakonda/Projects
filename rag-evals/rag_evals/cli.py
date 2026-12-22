"""CLI: run evals, or compare two configurations."""
from __future__ import annotations
import argparse, sys
from .harness import Config, compare, evaluate, render_markdown, write_report

def _config(args, prefix="") -> Config:
    return Config(chunk_size=getattr(args, f"{prefix}chunk_size"),
                  top_k=getattr(args, f"{prefix}top_k"),
                  refuse_threshold=getattr(args, f"{prefix}refuse_threshold"))

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rag-evals", description="Evaluate a RAG system on 50 questions.")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run the full evaluation")
    run.add_argument("--chunk-size", type=int, default=60)
    run.add_argument("--top-k", type=int, default=3)
    run.add_argument("--refuse-threshold", type=float, default=0.08)
    run.add_argument("--out-dir", default="reports")
    run.add_argument("--no-write", action="store_true", help="print only, write no files")

    cmp_ = sub.add_parser("compare", help="compare two configs with a diff table")
    for prefix, chunk, k in (("a-", 60, 3), ("b-", 25, 5)):
        cmp_.add_argument(f"--{prefix}chunk-size", type=int, default=chunk)
        cmp_.add_argument(f"--{prefix}top-k", type=int, default=k)
        cmp_.add_argument(f"--{prefix}refuse-threshold", type=float, default=0.08)
    cmp_.add_argument("--out-dir", default="reports")

    args = p.parse_args(argv)
    if args.cmd == "run":
        report = evaluate(_config(args))
        print(render_markdown(report))
        if not args.no_write:
            md, js = write_report(report, args.out_dir)
            print(f"\nWrote {md} and {js}", file=sys.stderr)
        return 0
    a_cfg = Config(args.a_chunk_size, args.a_top_k, args.a_refuse_threshold)
    b_cfg = Config(args.b_chunk_size, args.b_top_k, args.b_refuse_threshold)
    a, b, table = compare(a_cfg, b_cfg)
    print(f"# Config comparison\n\nA score {a['summary']['score']} · B score {b['summary']['score']}\n\n{table}")
    write_report(a, args.out_dir, "compare-a")
    write_report(b, args.out_dir, "compare-b")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

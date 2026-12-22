"""CLI: index a folder, ask questions, or run the bundled demo."""
import argparse, sys
from pathlib import Path
from .loader import load_documents
from .retriever import Retriever
from .answer import compose_answer

def build(folder):
    docs = load_documents(folder)
    if not docs:
        sys.exit(f"No .txt/.md documents found in {folder}")
    retriever = Retriever()
    n = retriever.index(docs)
    return docs, retriever, n

def ask(retriever, question, k=4):
    results = retriever.retrieve(question, k=k)
    print("\nQ:", question)
    print("A:", compose_answer(question, results))
    print("Retrieved:", ", ".join(f"{c.chunk_id} ({s:.3f})" for c, s in results))

def main(argv=None):
    parser = argparse.ArgumentParser(prog="rag-from-scratch",
        description="Hand-built RAG: loader, chunker, TF-IDF, cosine store, cited answers.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index", help="index a folder and show stats"); p.add_argument("folder")
    p = sub.add_parser("ask", help="ask one question"); p.add_argument("folder"); p.add_argument("question")
    p = sub.add_parser("chat", help="interactive Q&A"); p.add_argument("folder")
    sub.add_parser("demo", help="run demo questions on bundled sample docs")
    args = parser.parse_args(argv)

    folder = Path(__file__).parent.parent / "sample_docs" if args.cmd == "demo" else args.folder
    docs, retriever, n = build(folder)
    print(f"Indexed {len(docs)} documents -> {n} chunks, "
          f"vocabulary {len(retriever.embedder.idf)} terms.")
    if args.cmd == "index":
        for d in docs:
            print(f"  {d.doc_id}: {d.title}")
    elif args.cmd == "ask":
        ask(retriever, args.question)
    elif args.cmd == "chat":
        print("Type a question (blank line to quit).")
        while True:
            q = input("\n> ").strip()
            if not q:
                break
            ask(retriever, q)
    else:
        for q in ["What is retrieval augmented generation and why does it reduce hallucination?",
                  "How does an agent use tools and memory?",
                  "What is the capital of France?"]:
            ask(retriever, q)

if __name__ == "__main__":
    main()

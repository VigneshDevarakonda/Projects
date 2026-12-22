# RAG Evals — an evaluation harness for retrieval-augmented generation

Anyone can demo a RAG chatbot. The hard question is: **how good is it, and did my last change make it better or worse?** This project answers that with numbers. It runs a fixed dataset of 50 questions over 10 bundled documents, scores a built-in TF-IDF RAG baseline, and produces a report with a headline score (e.g. **44/50**), per-metric breakdowns, and a failure list showing exactly which questions broke.

Pure Python standard library. No API keys, no downloads.

## Quick start

```bash
cd rag-evals
python3 -m rag_evals run                 # full 50-question eval -> reports/report.md + .json
python3 -m rag_evals run --chunk-size 25 --top-k 5
python3 -m rag_evals compare             # A: chunk=60,k=3  vs  B: chunk=25,k=5, with diff table
python3 -m unittest discover -s tests -v # tests
```

## What's inside

| Piece | File |
|---|---|
| 10 original documents (fictional products) | `data/docs/*.md` |
| 50 questions: 45 answerable + 5 that must be refused | `data/questions.json` |
| TF-IDF RAG baseline (chunk → retrieve → extract → cite → refuse) | `rag_evals/rag.py` |
| Metrics | `rag_evals/metrics.py` |
| Harness, reports, config comparison | `rag_evals/harness.py` |
| CLI (`run`, `compare`) | `rag_evals/cli.py` |

A question **passes** when the answer's token F1 ≥ 0.5 *and* the citation points at the expected source (or, for unanswerable questions, when the system refuses).

## Why evals matter

- **Retrieval and generation fail differently.** A wrong answer can mean the right document was never retrieved, or it was retrieved and the answer still went wrong. Separate metrics tell you which layer to fix.
- **Refusal is a feature.** A RAG system that answers everything hallucinates on out-of-scope questions. The 5 refusal questions measure whether it knows what it doesn't know — and in the baseline run, that's exactly where it fails (see below).
- **Changes need diffs, not vibes.** Chunk size, top-k, and refusal threshold all trade off against each other. `compare` shows the metric deltas *and* which specific questions each config fixed or broke, so a "better average" can't hide a regression.

## How to read the metrics

| Metric | Meaning | Healthy sign |
|---|---|---|
| **Score x/50** | Questions passed (F1 + citation, or correct refusal) | Higher; watch it across changes |
| **Exact match** | Answer identical to expected after normalisation | Strict; low EM with high F1 = right content, different wording |
| **Token F1** | Word-overlap precision/recall of the answer | > 0.8 means answers are on-target |
| **Recall@k** | Expected source in the top-k retrieved docs | Low → fix chunking/embeddings first |
| **MRR** | How high the expected source ranks (1.0 = always first) | Low MRR + high recall → reranking would help |
| **Citation accuracy** | Cited source is the expected source | Low → answers may be right but ungrounded |
| **Refusal accuracy** | Unanswerable questions correctly refused | Low → hallucination risk; raise the threshold |
| **False refusals** | Answerable questions wrongly refused | The cost of an over-strict threshold |

## Baseline result (chunk=60, top_k=3)

Score **44/50** · Exact match 0.867 · Token F1 0.935 · Recall@3 1.000 · MRR 1.000 · Citation accuracy 1.000 · **Refusal accuracy 0.400**.

Retrieval is perfect on this dataset; the weakness is refusal — questions that merely *mention* a product ("What is the CEO's home address for AuroraDB?") score high enough to answer. Try `python3 -m rag_evals compare --b-refuse-threshold 0.25` to see the trade-off against false refusals. That loop — measure, change one knob, diff — is the whole point of the harness.

## Extending it

Swap `TfidfRag` for your own system (embeddings, hybrid search, an LLM generator): anything with `answer(question) -> Answer(answer, citation, retrieved, refused, top_score)` can be evaluated by `harness.evaluate`. Add documents to `data/docs/` and questions to `data/questions.json` to grow the dataset toward your real traffic.

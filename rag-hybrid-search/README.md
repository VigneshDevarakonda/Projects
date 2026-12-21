# RAG Hybrid Search

Grounded question answering over company documents, where every claim carries a citation you can mechanically verify — and where the system says "not in the docs" instead of inventing an answer.

Most RAG demos stop at "retrieve some chunks, ask an LLM, hope the citations are real." This project focuses on the parts that make such a system trustworthy and inspectable:

- **Hybrid retrieval** — BM25 keyword search and TF-IDF vector search run side by side and are fused with Reciprocal Rank Fusion. Every result shows its BM25 score, vector score, both ranks, and the fused score, so ranking decisions are never a black box.
- **Verifiable citations** — answers are composed extractively from retrieved chunks; each sentence carries a citation like `[incident-policy#chunk_1]`. A separate verifier checks that the cited chunk exists *and* that the supporting quote actually appears in it. A citation pointing at the wrong chunk fails.
- **Refusal over hallucination** — when retrieval evidence is weak (measured by IDF-weighted query-term coverage), the answerer refuses rather than guessing.
- **Zero dependencies** — Python 3.11+ standard library only. No pip installs, no API keys, no network. The demo, tests, and eval all run offline.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        A[.md / .txt docs] --> B[Chunker<br/>600 chars, 120 overlap<br/>exact char offsets]
        B --> C[(index.json<br/>chunks + metadata)]
    end
    subgraph Query
        Q[Question] --> D[BM25<br/>keyword scores]
        Q --> E[TF-IDF vectors<br/>cosine scores]
        C --> D
        C --> E
        D --> F[Reciprocal Rank Fusion<br/>k = 60]
        E --> F
        F --> G{Evidence<br/>strong enough?}
        G -- no --> H[Refuse:<br/>'Not in the docs']
        G -- yes --> I[Extractive answer<br/>sentences + citations]
        I --> J[Citation verifier<br/>quote must appear<br/>in cited chunk]
    end
```

## Quickstart

All commands run from the project root. Nothing to install.

```bash
# 1. Ingest the bundled sample corpus (4 fictional company docs, 13 chunks)
PYTHONPATH=src python3 -m rag_hybrid_search ingest --docs sample_docs --index index.json

# 2. Hybrid search with per-signal scores
PYTHONPATH=src python3 -m rag_hybrid_search search "annual leave days" --index index.json --top-k 3
# [employee-handbook#chunk_1] Lumenforge Employee Handbook bm25=6.934 (rank 1) vector=0.453 (rank 1) fused=0.03279
# ...

# 3. Ask a question; every claim sentence is cited
PYTHONPATH=src python3 -m rag_hybrid_search ask \
  "How many days of paid annual leave do full-time employees receive?" \
  --index index.json --output answer.json
# Full-time employees receive 25 days of paid annual leave each calendar year,
# in addition to public holidays. [employee-handbook#chunk_1] ...
# [Citation verification: 3/3 passed]

# 4. Independently verify the citations in that answer file
PYTHONPATH=src python3 -m rag_hybrid_search verify --index index.json --answer-file answer.json
# PASS [employee-handbook#chunk_1] quote found verbatim in the cited chunk
# Citation verification: 3/3 passed

# 5. Out-of-corpus questions are refused, not hallucinated
PYTHONPATH=src python3 -m rag_hybrid_search ask "Who won the football match last night?" --index index.json
# Not in the docs: I could not find enough supporting evidence ...

# Or run the whole story (including a tampered-citation check) in one go:
python3 scripts/demo.py
```

Try swapping a citation in `answer.json` for a different chunk and re-running `verify` — it exits non-zero and tells you the quote is not in the cited chunk.

## Sample corpus

`sample_docs/` contains four original, fictional documents for an invented company ("Lumenforge"): an employee handbook, a product FAQ, an incident response policy, and a security policy. They are deliberately written so some questions are answerable ("How quickly must the on-call engineer acknowledge a severity one incident?") and others are not ("How do I bake a sourdough loaf at home?") — both behaviours are exercised by the eval.

Point `--docs` at any folder of `.md`/`.txt` files to index your own documents. Document ids are slugified filenames; titles come from the first `#` heading.

## Evaluation

`eval/cases.json` holds 13 labelled cases: 10 answerable questions with their expected source document, and 3 out-of-corpus questions that must be refused.

```bash
python3 eval/run_eval.py
# recall@3:           1.00 (10/10)
# citation pass rate:  1.00 (29/29)
# refusal accuracy:    1.00 (3/3)
```

The script exits non-zero if any metric drops below its floor, so it can gate CI. Note what each metric does and does not prove: recall@k measures retrieval, citation pass rate measures grounding of what was said, and refusal accuracy measures knowing when to stay silent. None of them measure answer *completeness* — that needs human-labelled answer keys, listed in the roadmap.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
# Ran 19 tests ... OK
```

Coverage includes chunk offsets/overlap, BM25 and TF-IDF ranking, RRF fusion arithmetic, index persistence round-trips, grounded answering, refusal (including a partially-overlapping question designed to trap naive keyword matching), and citation verification — including a tampered citation and a non-existent one, both of which must fail.

## Design decisions and trade-offs

**RRF instead of score normalisation.** BM25 scores and cosine similarities live on incomparable scales. Normalising them (min-max, z-score) is corpus-dependent and brittle when one signal returns a single outlier. Reciprocal Rank Fusion only uses ranks, so the two signals combine robustly with no tuning beyond the conventional `k=60`.

**TF-IDF vectors instead of a neural embedder.** This keeps the project dependency-free and deterministic, at the cost of semantic matching: "time off" will not match "annual leave" unless the words overlap. That is exactly why BM25 runs alongside — and why the embedder is a small protocol (`EmbeddingModel` in `embeddings.py`) rather than hard-wired. A signed hashing embedder is included as a second implementation proving the interface; TF-IDF ranks better on small corpora, so it is the default.

**Extractive answers instead of generated ones.** Copying sentences out of chunks makes grounding true by construction and verification exact. The trade-off is fluency: answers read like quoted policy, because they are. The `Claim` type (text + citation + verbatim quote) is the contract an LLM generator would have to satisfy, and the verifier would enforce it unchanged — see below.

**JSON index, statistics rebuilt on load.** The persisted file stores chunks and metadata only. BM25 statistics and TF-IDF vectors are deterministic functions of the chunk texts, so rebuilding them on load keeps the file small, diffable, and impossible to desynchronise from its corpus. The cost is load time that grows with corpus size; at thousands of chunks this is still milliseconds-to-seconds, and a binary format is a roadmap item, not a prerequisite.

**IDF-weighted coverage for refusal.** A raw "share of query words found" check is fooled by generic words: *"What will the stock market do next quarter?"* shares "next" and "quarter" with a security policy. Weighting terms by IDF (with unseen terms at maximum weight) makes the missing load-bearing words — "stock", "market" — dominate the decision. A second guard requires at least one retrieved sentence to share two key terms with the question. Both thresholds are constants in `answering.py`, deliberately visible and tunable rather than buried.

**Character-window chunking with boundary snapping.** Fixed-size windows with overlap are simple and predictable; snapping ends to paragraph/sentence/word boundaries avoids mid-sentence cuts, and exact `char_start`/`char_end` offsets mean every chunk can be traced back to its source span (`chunk.text == doc.text[start:end]`, asserted in tests).

## Failure modes

- **Synonym blindness.** With TF-IDF/BM25, a question phrased entirely in words the docs never use will be refused even if the answer is present. This is the main reason to plug in a real embedding model for production use.
- **Refusal threshold sensitivity.** The coverage threshold (0.34) is tuned on a tiny corpus. On a larger, noisier corpus it needs recalibration against labelled answerable/unanswerable sets — the eval harness is the tool for that.
- **Sentence extraction limits.** Claims are single sentences. Answers that require combining facts across sentences or documents will be partial, and tables/lists with heavy markup are skipped rather than risk unverifiable text.
- **Stale index.** The index is a snapshot; editing docs without re-running `ingest` means answers cite the old text. Verification still passes — against the snapshot — so re-ingest belongs in any deployment pipeline.
- **Scale.** Search scores every chunk per query (linear scan). Fine for thousands of chunks; an inverted index / ANN structure is needed beyond that.

## Plugging in real embeddings and an LLM

**Embeddings:** implement the `EmbeddingModel` protocol (`fit` + `embed`) in `embeddings.py` — for example wrapping sentence-transformers or a hosted embeddings API — and pass it to `HybridIndex(chunks, embedder=...)`. Retrieval, fusion, answering, and verification are embedder-agnostic. (Dense vectors can be represented as sparse dicts keyed by dimension, or the vector type widened to `list[float]`.)

**LLM generation:** replace `answer_question` with a generator that receives the retrieved chunks and must return `Claim` objects whose `quote` is a verbatim span of the cited chunk. Then run `verify_answer` on its output and refuse/retry on failure. The grounding contract stays identical; only fluency improves. This is the intended production shape: generation is replaceable, verification is not optional.

## Roadmap

- Dense embedding adapter (sentence-transformers / hosted API) behind the existing protocol
- LLM generator with verify-and-retry loop, measured against the extractive baseline
- Answer-completeness eval with human-labelled answer keys, plus threshold calibration curves
- Incremental ingestion (re-chunk only changed documents) and index freshness checks
- Inverted-index / ANN retrieval for larger corpora; SQLite storage option
- Reranking stage (cross-encoder) between fusion and answering

## Project layout

```
src/rag_hybrid_search/
  ingestion.py     load .md/.txt docs, slug ids, titles
  chunking.py      overlapping chunks with exact offsets
  bm25.py          Okapi BM25 keyword scoring
  embeddings.py    EmbeddingModel protocol, TF-IDF + hashing embedders
  fusion.py        Reciprocal Rank Fusion
  index.py         persistent hybrid index (JSON), scored search
  answering.py     extractive grounded answers + refusal logic
  verification.py  citation existence + verbatim-quote checks
  cli.py           ingest / search / ask / verify
sample_docs/       fictional company corpus (original text)
eval/              labelled cases + recall/citation/refusal evaluation
tests/             unittest suite (19 tests)
scripts/demo.py    offline end-to-end demo
```

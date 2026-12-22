# RAG from Scratch

A complete Retrieval-Augmented Generation pipeline built by hand in pure
Python (standard library only — no LangChain, no vector database, no API
keys). Every stage is small enough to read in one sitting and explain in an
interview.

## Run it

```bash
python3 -m rag_from_scratch demo                       # bundled sample docs
python3 -m rag_from_scratch index sample_docs          # indexing stats
python3 -m rag_from_scratch ask sample_docs "How does cosine similarity work?"
python3 -m rag_from_scratch chat path/to/your/docs     # interactive Q&A
python3 -m unittest discover -s tests -v               # 9 tests
```

## The six stages

| # | Stage | File | Idea |
|---|-------|------|------|
| 1 | Loader | `loader.py` | Read `.txt`/`.md` files recursively into `Document`s |
| 2 | Chunker | `chunker.py` | Sliding window (~500 chars, 80 overlap), snapped to word boundaries, offsets kept for citations |
| 3 | Embeddings | `embeddings.py` | TF-IDF sparse vectors, hand-derived below |
| 4 | Vector store | `vector_store.py` | In-memory brute-force cosine search |
| 5 | Retriever | `retriever.py` | Wires stages 1–4; embeds the query the same way as documents |
| 6 | Answer | `answer.py` | Extractive: quotes best-overlapping sentences with `[doc#chunk]` citations; refuses out-of-corpus questions |

## The maths

**TF-IDF.** A term matters if it is frequent in this chunk but rare overall:

```
tf(t, d) = 1 + log(count(t, d))              sublinear: the 10th repeat adds little
idf(t)   = log((1 + N) / (1 + df(t))) + 1    rare terms weigh more; +1 smoothing
v(t)     = tf(t, d) * idf(t),  then L2-normalise:  v /= sqrt(sum(v^2))
```

**Cosine similarity** compares vector direction, ignoring length:

```
cos(a, b) = (a . b) / (|a| |b|)    in [-1, 1]; 1 = identical direction
```

Because vectors are pre-normalised, cosine is just a dot product — which is
why the whole store is a dict of `{term: weight}` and search is one loop.
Brute force is O(chunks × terms); approximate nearest-neighbour indexes
(HNSW, IVF) exist to skip most of that work at million-chunk scale.

**Refusal.** If the best chunk scores below a threshold, the composer
returns a refusal instead of stitching together irrelevant sentences. A
confident invented answer is worse than an honest "not in the documents".

## Sample corpus

`sample_docs/` contains four short original notes (RAG, agents,
embeddings/vector search, LLM evaluation) so the demo and tests run offline
with relevant, citable answers.

## What I'd add next

Dense embeddings for synonyms/paraphrase, hybrid BM25 + dense ranking with
reciprocal rank fusion, a reranker, and an eval set measuring recall@k and
citation faithfulness on every change.

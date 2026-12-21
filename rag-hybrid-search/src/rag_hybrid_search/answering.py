"""Grounded extractive answering.

The answerer only ever copies sentences out of retrieved chunks, so every
claim is supported by construction and carries the citation of the chunk it
came from. When retrieval looks weak it refuses instead of guessing.

Extension point: swap ``answer_question`` for an LLM-backed generator that
receives the same retrieved chunks and must return ``Claim`` objects whose
``quote`` fields are verbatim spans of the cited chunk. The verifier in
``verification.py`` then enforces exactly the same contract on model output
as it does on this extractive baseline — generation can change, grounding
checks do not have to.
"""

from __future__ import annotations

import math

from .index import HybridIndex
from .models import Answer, Claim, SearchResult
from .text import split_sentences, tokenize

# Refuse when fewer than this share of the question's content words appear
# anywhere in the top retrieved chunks — a cheap, inspectable proxy for
# "the corpus does not talk about this".
MIN_QUERY_COVERAGE = 0.34
MAX_CLAIMS = 3


def _query_coverage(
    index: HybridIndex, question: str, results: list[SearchResult]
) -> float:
    """IDF-weighted share of the question's terms present in retrieved chunks.

    Weighting matters: "what will the stock market do next quarter?" shares
    only generic words (next, quarter) with a security policy, while its
    load-bearing terms (stock, market) are absent. Unseen terms get the
    maximum IDF so missing key terms count heavily against coverage.
    """
    query_terms = set(tokenize(question))
    if not query_terms:
        return 0.0
    covered: set[str] = set()
    for result in results:
        covered |= query_terms & set(tokenize(result.chunk.text))
    idf = index.bm25.idf
    max_idf = max(idf.values(), default=1.0)
    total = sum(idf.get(term, max_idf) for term in query_terms)
    if total == 0:
        return 0.0
    return sum(idf.get(term, max_idf) for term in covered) / total


def answer_question(
    index: HybridIndex, question: str, *, top_k: int = 5
) -> Answer:
    results = index.search(question, top_k=top_k)
    if not results:
        return Answer(
            question=question,
            refused=True,
            refusal_reason="no chunk matched the question at all",
            results=[],
        )

    coverage = _query_coverage(index, question, results)
    if coverage < MIN_QUERY_COVERAGE:
        return Answer(
            question=question,
            refused=True,
            refusal_reason=(
                f"only {coverage:.0%} of the question's key terms appear in "
                "the retrieved chunks"
            ),
            results=results,
        )

    query_terms = set(tokenize(question))
    candidates: list[tuple[float, int, Claim]] = []
    best_overlap = 0
    seen_sentences: set[str] = set()
    for rank, result in enumerate(results):
        for sentence in split_sentences(result.chunk.text):
            if sentence in seen_sentences:
                continue
            seen_sentences.add(sentence)
            overlap = len(query_terms & set(tokenize(sentence)))
            if overlap == 0:
                continue
            best_overlap = max(best_overlap, overlap)
            # Reward term overlap, mildly prefer shorter (denser) sentences.
            score = overlap / math.sqrt(len(tokenize(sentence)) or 1)
            candidates.append(
                (
                    score,
                    rank,
                    Claim(
                        text=sentence,
                        citation_id=result.chunk.citation_id,
                        quote=sentence,
                    ),
                )
            )

    if not candidates or best_overlap < min(2, len(query_terms)):
        # A single shared generic word ("home", "quarter") is not evidence.
        return Answer(
            question=question,
            refused=True,
            refusal_reason="no retrieved sentence shares enough key terms with the question",
            results=results,
        )

    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen = candidates[:MAX_CLAIMS]
    # Present claims in retrieval order so the answer reads top-down.
    chosen.sort(key=lambda item: item[1])
    return Answer(
        question=question,
        claims=[claim for _, _, claim in chosen],
        results=results,
    )

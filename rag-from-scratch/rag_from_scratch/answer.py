"""Stage 6 - extractive answer composer with citations.

No LLM: pick the sentences from retrieved chunks that overlap the question
most, quote them, and cite each with its [doc#chunk] handle. If retrieval
confidence is too low, refuse instead of hallucinating.
"""
import re
from .embeddings import tokenize

REFUSAL = "I don't have enough information in the indexed documents to answer that."
MIN_SCORE = 0.05

def _sentences(text):
    clean = re.sub(r"^#+\s+.*$", "", text, flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean.replace("\n", " "))
            if len(s.strip()) > 25]

def compose_answer(query, results, max_sentences=3):
    if not results or results[0][1] < MIN_SCORE:
        return REFUSAL
    q_terms = set(tokenize(query))
    candidates = []
    for chunk, score in results:
        for sent in _sentences(chunk.text):
            overlap = len(q_terms & set(tokenize(sent)))
            if overlap:
                candidates.append((overlap + score, sent, chunk.chunk_id))
    if not candidates:
        return REFUSAL
    candidates.sort(key=lambda c: c[0], reverse=True)
    picked, seen = [], set()
    for _, sent, cid in candidates:
        if sent not in seen:
            picked.append(f"{sent} [{cid}]")
            seen.add(sent)
        if len(picked) >= max_sentences:
            break
    return " ".join(picked)

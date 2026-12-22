"""Pure metric functions for RAG evaluation."""
from __future__ import annotations
import re
from collections import Counter

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokens(text: str) -> list[str]:
    return normalize(text).split()

def exact_match(prediction: str, expected: str) -> float:
    return 1.0 if normalize(prediction) == normalize(expected) else 0.0

def token_f1(prediction: str, expected: str) -> float:
    pred, exp = Counter(tokens(prediction)), Counter(tokens(expected))
    if not pred and not exp:
        return 1.0
    if not pred or not exp:
        return 0.0
    overlap = sum((pred & exp).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(pred.values())
    recall = overlap / sum(exp.values())
    return 2 * precision * recall / (precision + recall)

def recall_at_k(retrieved: list[str], expected_source: str | None, k: int) -> float:
    if expected_source is None:
        return 0.0
    return 1.0 if expected_source in retrieved[:k] else 0.0

def reciprocal_rank(retrieved: list[str], expected_source: str | None) -> float:
    if expected_source is None:
        return 0.0
    for i, doc in enumerate(retrieved, start=1):
        if doc == expected_source:
            return 1.0 / i
    return 0.0

def citation_accuracy(cited: str | None, expected_source: str | None) -> float:
    return 1.0 if cited is not None and cited == expected_source else 0.0

def refusal_correct(refused: bool, answerable: bool) -> float:
    return 1.0 if refused == (not answerable) else 0.0

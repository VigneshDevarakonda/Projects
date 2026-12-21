"""Tokenisation and sentence splitting (shared by every retrieval signal)."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a an and are as at be by do does for from how i in is it me my of on or
    our the their they this to was we what when where which who why will with
    you your can could should would there here if then than so such into
    about over under after before during between each other more most any
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"[^.!?\n][^.!?]*[.!?]")


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Return sentences that are exact (stripped) substrings of ``text``.

    Markdown headings and list markers are skipped so extracted claims read
    as plain prose and still verify verbatim against their source chunk.
    """
    sentences: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        stripped = re.sub(r"^[-*]\s+", "", stripped)
        stripped = re.sub(r"^\d+[.)]\s+", "", stripped)
        for match in _SENTENCE_RE.finditer(stripped):
            sentence = match.group(0).strip()
            # Bold markers would break verbatim verification; skip such lines'
            # marked-up sentences rather than silently rewriting them.
            if "**" in sentence or "`" in sentence:
                continue
            if len(sentence.split()) >= 4:
                sentences.append(sentence)
    return sentences


def normalize_for_match(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace — for quote checks."""
    return " ".join(_TOKEN_RE.findall(text.lower()))

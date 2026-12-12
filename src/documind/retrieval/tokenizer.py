"""A small, dependency-free tokenizer used for the keyword index."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    [
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has",
        "have", "how", "if", "in", "into", "is", "it", "its", "of", "on", "or", "s",
        "so", "such", "than", "that", "the", "their", "then", "there", "these", "they",
        "this", "to", "was", "we", "were", "what", "when", "where", "which", "who",
        "why", "will", "with", "you", "your", "do", "does", "did", "can", "could",
        "should", "would", "not", "no",
    ]  # fmt: skip
)


def _stem(token: str) -> str:
    """Very light plural stripping so ``heaps`` matches ``heap``."""
    if len(token) > 3 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, strip plurals."""
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]

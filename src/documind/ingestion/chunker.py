"""Sentence-aware, overlapping chunking.

Sizes are counted in words, a simple proxy for tokens. Each page is chunked on
its own so that every chunk maps to exactly one page for citations.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from documind.models import Page

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on ``. ! ?`` followed by whitespace."""
    text = " ".join(text.split())
    if not text:
        return []
    return [s for s in _SENTENCE_SPLIT.split(text) if s]


def _split_long(sentence: str, max_words: int) -> list[str]:
    words = sentence.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split ``text`` into chunks of at most ``chunk_size`` words.

    Consecutive chunks share up to ``overlap`` words, carried over as whole
    trailing sentences. Sentences longer than ``chunk_size`` are cut by words.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    pieces: list[str] = []
    for sentence in split_sentences(text):
        if len(sentence.split()) > chunk_size:
            pieces.extend(_split_long(sentence, chunk_size))
        else:
            pieces.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for piece in pieces:
        n = len(piece.split())
        if current and current_words + n > chunk_size:
            chunks.append(" ".join(current))
            # Carry trailing sentences (up to `overlap` words) into the next chunk.
            carried: list[str] = []
            carried_words = 0
            for prev in reversed(current):
                pw = len(prev.split())
                if carried_words + pw > overlap:
                    break
                carried.insert(0, prev)
                carried_words += pw
            current, current_words = carried, carried_words
            if current_words + n > chunk_size:  # cannot fit even with overlap
                current, current_words = [], 0
        current.append(piece)
        current_words += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(
    pages: Iterable[Page], chunk_size: int = 500, overlap: int = 80
) -> list[tuple[int, str]]:
    """Chunk every page, returning ``(page_number, chunk_text)`` pairs in order."""
    result: list[tuple[int, str]] = []
    for page in pages:
        for text in chunk_text(page.text, chunk_size, overlap):
            result.append((page.page, text))
    return result

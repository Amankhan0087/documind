import pytest

from documind.ingestion.chunker import chunk_pages, chunk_text, split_sentences
from documind.models import Page


def test_split_sentences():
    assert split_sentences("One. Two!  Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("   ") == []


def test_short_text_is_single_chunk():
    assert chunk_text("A short note. Nothing more.", 50, 10) == ["A short note. Nothing more."]


def test_chunks_respect_size_and_overlap():
    sentences = [f"Sentence number {i} has exactly seven words." for i in range(10)]
    chunks = chunk_text(" ".join(sentences), chunk_size=20, overlap=8)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.split()) <= 20
    # consecutive chunks share a sentence (overlap)
    first_last = split_sentences(chunks[0])[-1]
    assert first_last in chunks[1]


def test_no_text_is_lost():
    text = " ".join(f"Sentence {i} is here." for i in range(30))
    chunks = chunk_text(text, chunk_size=15, overlap=0)
    assert " ".join(chunks).split() == text.split()


def test_very_long_sentence_is_cut_by_words():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_text(text, chunk_size=30, overlap=5)
    assert all(len(c.split()) <= 30 for c in chunks)
    assert len(chunks) >= 4


def test_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("x", 0, 0)
    with pytest.raises(ValueError):
        chunk_text("x", 10, 10)


def test_chunk_pages_keeps_page_numbers():
    pages = [Page("d.txt", 1, "First page text."), Page("d.txt", 3, "Third page text.")]
    assert chunk_pages(pages, 50, 5) == [(1, "First page text."), (3, "Third page text.")]

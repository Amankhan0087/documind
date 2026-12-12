"""Plain data types shared across the package."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    """One page of text extracted from a document."""

    doc_name: str
    page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A retrievable passage with the metadata needed for citations."""

    id: int
    doc_name: str
    page: int
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.doc_name}, p.{self.page}]"


@dataclass(frozen=True)
class SearchResult:
    """A chunk together with its retrieval score."""

    chunk: Chunk
    score: float

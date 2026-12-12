"""End-to-end ingestion: bytes -> pages -> chunks -> indexed in the engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from documind.ingestion.chunker import chunk_pages
from documind.ingestion.loader import content_hash, load_document
from documind.retrieval.engine import RetrievalEngine


@dataclass(frozen=True)
class IngestResult:
    doc_name: str
    status: Literal["added", "duplicate"]
    chunks: int


def ingest_bytes(
    engine: RetrievalEngine,
    doc_name: str,
    data: bytes,
    chunk_size: int = 500,
    overlap: int = 80,
) -> IngestResult:
    """Load, chunk and index a document. Re-ingesting identical bytes is a no-op.

    Raises :class:`~documind.ingestion.loader.DocumentLoadError` for bad files.
    """
    digest = content_hash(data)
    if engine.has_document(digest):
        return IngestResult(doc_name, "duplicate", 0)
    pages = load_document(doc_name, data)
    items = chunk_pages(pages, chunk_size, overlap)
    added = engine.add_chunks(doc_name, items, content_hash=digest)
    return IngestResult(doc_name, "added", added)

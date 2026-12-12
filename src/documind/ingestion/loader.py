"""Load PDF and plain-text documents into per-page text."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

from documind.models import Page

_PAGE_BREAK = re.compile(r"\f|^\s*\[\[page\]\]\s*$", re.MULTILINE)


class DocumentLoadError(Exception):
    """Raised when a document cannot be read or contains no text."""


def content_hash(data: bytes) -> str:
    """SHA-256 of the raw bytes, used to detect re-uploads of the same file."""
    return hashlib.sha256(data).hexdigest()


def load_pdf(name: str, data: bytes) -> list[Page]:
    """Extract text from each page of a PDF (page numbers start at 1)."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentLoadError(f"{name} is password protected.")
        pages = [
            Page(name, number, (page.extract_text() or "").strip())
            for number, page in enumerate(reader.pages, start=1)
        ]
    except DocumentLoadError:
        raise
    except (PyPdfError, ValueError, OSError) as exc:
        raise DocumentLoadError(f"{name} could not be read as a PDF: {exc}") from exc
    return _require_text(name, pages)


def load_text(name: str, data: bytes) -> list[Page]:
    """Decode a text file. Pages are separated by a form feed or a ``[[page]]`` line."""
    text = data.decode("utf-8", errors="replace")
    parts = _PAGE_BREAK.split(text)
    pages = [Page(name, number, part.strip()) for number, part in enumerate(parts, start=1)]
    return _require_text(name, pages)


def load_document(name: str, data: bytes) -> list[Page]:
    """Load ``data`` as a PDF or text file based on the extension of ``name``."""
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(name, data)
    if suffix in {".txt", ".md"}:
        return load_text(name, data)
    raise DocumentLoadError(f"Unsupported file type {suffix or '(none)'}; use PDF or TXT.")


def _require_text(name: str, pages: list[Page]) -> list[Page]:
    if not any(p.text for p in pages):
        raise DocumentLoadError(
            f"{name} has no extractable text (it may be scanned images or empty)."
        )
    return [p for p in pages if p.text]

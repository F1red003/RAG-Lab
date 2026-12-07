from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader

MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB
MAX_PAGES = 500
MAX_PASSAGES = 3000


def chunks(text: str, window: int = 160, overlap: int = 32) -> list[str]:
    """Split text into overlapping word windows."""
    if overlap >= window:
        raise ValueError("overlap must be smaller than window")
    words = text.split()
    if not words:
        return []
    step = window - overlap
    result: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + window]
        if not piece:
            break
        result.append(" ".join(piece))
        if start + window >= len(words):
            break
    return result


def extract_pdf(
    source: bytes | BinaryIO | str | Path,
    filename: str | None = None,
) -> tuple[list[tuple[str, int, str]], int]:
    """Extract (filename, 1-based page_number, passage) rows and total page count."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        raw = path.read_bytes()
        name = filename or path.name
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        name = filename or "document.pdf"
    else:
        raw = source.read()
        name = filename or getattr(source, "name", "document.pdf")

    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"PDF exceeds the 25 MiB limit ({len(raw)} bytes).")

    reader = PdfReader(io.BytesIO(raw))
    num_pages = len(reader.pages)
    if num_pages > MAX_PAGES:
        raise ValueError(f"PDF exceeds the {MAX_PAGES}-page limit ({num_pages} pages).")

    rows: list[tuple[str, int, str]] = []
    for page_number, page in enumerate(reader.pages, 1):
        for passage in chunks(page.extract_text() or ""):
            rows.append((name, page_number, passage))
            if len(rows) > MAX_PASSAGES:
                raise ValueError(
                    f"PDF exceeds the {MAX_PASSAGES}-passage limit. Split the document."
                )

    return rows, num_pages

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from src.schemas import PageDocument


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _clean_page_text(text: str) -> str:
    lines: list[str] = []
    for raw_line in text.replace("\x00", " ").splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line or line.isdigit():
            continue
        if line.startswith("Laws of the Game 2026/27") and "|" in line:
            continue
        lines.append(line)
    return "\n".join(lines)


def load_pdf(path: Path) -> list[PageDocument]:
    path = path.resolve()
    document_hash = file_sha256(path)
    reader = PdfReader(path)
    pages: list[PageDocument] = []
    for index, page in enumerate(reader.pages):
        raw_text = page.extract_text() or ""
        cleaned = _clean_page_text(raw_text)
        if not cleaned:
            continue
        pages.append(
            PageDocument(
                source_path=str(path),
                source_name=path.name,
                document_hash=document_hash,
                page_number=index + 1,
                text=cleaned,
                raw_text=raw_text,
            )
        )
    return pages

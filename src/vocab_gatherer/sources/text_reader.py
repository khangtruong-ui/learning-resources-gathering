"""Text extraction for plain text, markdown, subtitles (SRT/VTT), PDF, and DOCX."""

from __future__ import annotations

import re
from pathlib import Path

SRT_INDEX_RE = re.compile(r"^\d+\s*$")
TIMESTAMP_RE = re.compile(
    r"^\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}.*$"
)
HTML_TAG_RE = re.compile(r"<[^>]+>")


def extract_subtitle_text(raw: str) -> str:
    """Strip VTT/SRT headers, cue numbers, timestamps, and inline tags."""
    lines: list[str] = []
    seen_prev: str | None = None
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE")):
            continue
        if SRT_INDEX_RE.match(stripped) or TIMESTAMP_RE.match(stripped):
            continue
        cleaned = HTML_TAG_RE.sub("", stripped).strip()
        if cleaned and cleaned != seen_prev:
            lines.append(cleaned)
            seen_prev = cleaned
    return "\n".join(lines)


def extract_text_file(path: Path) -> str:
    """Extract text from .txt, .md, .srt, .vtt, .pdf, or .docx files."""
    suffix = path.suffix.lower()

    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")

    if suffix in {".srt", ".vtt"}:
        return extract_subtitle_text(path.read_text(encoding="utf-8", errors="replace"))

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "PDF extraction requires 'pypdf'. Install with: pip install vocab-gatherer[docs]"
            ) from exc
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(p.strip() for p in pages if p.strip())

    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError(
                "DOCX extraction requires 'python-docx'. Install with: pip install vocab-gatherer[docs]"
            ) from exc
        doc = Document(str(path))
        return "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())

    raise ValueError(f"Unsupported document extension: {suffix}")

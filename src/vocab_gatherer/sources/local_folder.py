"""Local file and directory ingestor supporting EPUB, text, markdown, subtitles, PDF, and DOCX."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vocab_gatherer.core.interfaces import SourceIngestor
from vocab_gatherer.core.models import SourceDocument
from vocab_gatherer.sources.epub_reader import extract_epub_text
from vocab_gatherer.sources.text_reader import extract_text_file

if TYPE_CHECKING:
    from vocab_gatherer.core.cache import VocabCache

SUPPORTED_EXTENSIONS = {".epub", ".txt", ".md", ".srt", ".vtt", ".pdf", ".docx"}


def _is_kepub_duplicate(file_path: Path, all_files_set: set[Path]) -> bool:
    """Detect whether a *.kepub.epub file duplicates a sibling/parent *.epub file."""
    name = file_path.name
    if not name.lower().endswith(".kepub.epub"):
        return False
    regular_name = name[:-len(".kepub.epub")] + ".epub"
    candidates = [
        file_path.parent / regular_name,
        file_path.parent.parent / regular_name,
    ]
    return any(cand in all_files_set for cand in candidates)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class LocalFolderIngestor(SourceIngestor):
    """Ingests local documents or directories recursively with mtime+size cache skipping."""

    name = "local_folder"

    def can_handle(self, target: str) -> bool:
        if target.startswith(("http://", "https://")):
            return False
        return Path(target).exists()

    def ingest(
        self,
        target: str,
        lang: str,
        cache: VocabCache,
        **options: Any,
    ) -> Iterator[SourceDocument]:
        root = Path(target).resolve()
        skip_kepub_duplicates: bool = options.get("skip_kepub_duplicates", True)
        force_refetch: bool = options.get("force_refetch", False)

        if root.is_file():
            files = [root]
            base_dir = root.parent
        elif root.is_dir():
            files = sorted(
                p
                for p in root.rglob("*")
                if p.is_file()
                and p.suffix.lower() in SUPPORTED_EXTENSIONS
                and not p.name.startswith("._")
            )
            base_dir = root
        else:
            raise FileNotFoundError(f"Target path does not exist: {target}")

        all_files_set = set(files)

        for file_path in files:
            if skip_kepub_duplicates and _is_kepub_duplicate(file_path, all_files_set):
                continue

            rel_path = file_path.relative_to(base_dir).as_posix() if root.is_dir() else file_path.name
            source_group = rel_path.split("/")[0] if "/" in rel_path else root.name
            doc_id = f"file:{file_path}"
            stat = file_path.stat()

            if not force_refetch:
                cached = cache.get_document(doc_id)
                if (
                    cached is not None
                    and cached.status == "ok"
                    and cached.metadata.get("file_size") == stat.st_size
                    and cached.metadata.get("mtime_ns") == stat.st_mtime_ns
                ):
                    continue

            suffix = file_path.suffix.lower()
            source_type = "epub" if suffix == ".epub" else suffix.lstrip(".")
            metadata = {
                "filename": file_path.name,
                "relative_path": rel_path,
                "file_size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }

            try:
                if suffix == ".epub":
                    raw_text = extract_epub_text(file_path)
                else:
                    raw_text = extract_text_file(file_path)
                yield SourceDocument(
                    doc_id=doc_id,
                    source_type=source_type,
                    source_group=source_group,
                    uri=str(file_path),
                    lang=lang,
                    content_hash=_sha256_text(raw_text),
                    raw_text=raw_text,
                    metadata=metadata,
                    status="ok",
                )
            except Exception as exc:
                yield SourceDocument(
                    doc_id=doc_id,
                    source_type=source_type,
                    source_group=source_group,
                    uri=str(file_path),
                    lang=lang,
                    content_hash="",
                    raw_text="",
                    metadata=metadata,
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )

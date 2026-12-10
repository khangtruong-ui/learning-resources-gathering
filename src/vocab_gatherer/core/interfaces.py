"""Abstract interfaces for sources, language processors, and exporters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vocab_gatherer.core.models import (
    ExtractedTerm,
    ExportRow,
    LevelScale,
    LexiconEntry,
    SourceDocument,
)

if TYPE_CHECKING:
    from vocab_gatherer.core.cache import VocabCache


class SourceIngestor(ABC):
    """Extracts raw text documents from a class of sources (folders, YouTube, etc.)."""

    name: str

    @abstractmethod
    def can_handle(self, target: str) -> bool:
        """Return True if this ingestor handles the given file/folder/URL target."""

    @abstractmethod
    def ingest(
        self,
        target: str,
        lang: str,
        cache: VocabCache,
        **options: Any,
    ) -> Iterator[SourceDocument]:
        """Yield SourceDocument objects from target, consulting cache to skip unchanged items."""


class LanguageProcessor(ABC):
    """Language-specific tokenization, phrase extraction, dictionary lookup, and leveling."""

    code: str
    aliases: tuple[str, ...] = ()
    name: str
    level_scale: LevelScale

    @abstractmethod
    def extract_terms(self, text: str) -> list[ExtractedTerm]:
        """Extract words, compound words, and phrases from raw text."""

    @abstractmethod
    def lookup_and_classify(self, term: str, reading: str = "") -> LexiconEntry:
        """Return dictionary definition and proficiency classification for a term."""

    def format_definition(
        self,
        entry: LexiconEntry,
        include_reading: bool = True,
        include_sino_vietnamese: bool = False,
    ) -> str:
        """Format a LexiconEntry definition string for export."""
        if include_reading and entry.reading and entry.reading != entry.term:
            return f"[{entry.reading}] {entry.definition}"
        return entry.definition

    def supported_export_columns(self) -> tuple[str, ...]:
        """Return export column identifiers supported for this language."""
        return ("word", "definition", "meaning", "reading", "level", "type", "freq")

    def export_presets(self) -> dict[str, tuple[str, ...]]:
        """Return named column presets supported for this language."""
        return {"default": ("word", "definition")}

    def extra_export_fields(self, entry: LexiconEntry) -> dict[str, str]:
        """Return language-specific fields (e.g. romaji, kanji) for a lexicon entry."""
        return {}

    def is_likely_proper_name_burst(self, word: str) -> bool:
        """Return True if word form is prone to single-source character-name bursts."""
        return False


class VocabExporter(ABC):
    """Writes filtered vocabulary rows to an output format."""

    name: str

    @abstractmethod
    def export(
        self,
        rows: Iterable[ExportRow],
        output_path: Path,
        **options: Any,
    ) -> int:
        """Export rows to output_path and return the number of exported rows."""

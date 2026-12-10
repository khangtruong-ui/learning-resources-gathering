"""Core domain models for multi-language vocabulary gathering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

TermType = Literal["word", "compound", "phrase"]
SortOrder = Literal["frequency_desc", "level_desc", "level_asc", "alpha"]
NameFilterStrength = Literal["off", "balanced", "strict"]


@dataclass(frozen=True)
class LevelInfo:
    """Represents a proficiency level on an ordered scale."""

    name: str
    rank: int
    is_unlisted: bool = False


class LevelScale:
    """Ordered proficiency scale for a language (e.g. N5..N1 + BEYOND_N1)."""

    def __init__(
        self,
        levels: list[LevelInfo],
        aliases: dict[str, str] | None = None,
    ) -> None:
        if not levels:
            raise ValueError("LevelScale requires at least one LevelInfo")
        self._levels = sorted(levels, key=lambda lvl: lvl.rank)
        self._by_name: dict[str, LevelInfo] = {
            lvl.name.upper(): lvl for lvl in self._levels
        }
        self._aliases: dict[str, str] = {
            k.upper(): v.upper() for k, v in (aliases or {}).items()
        }
        unlisted = [lvl for lvl in self._levels if lvl.is_unlisted]
        self.unlisted_level: LevelInfo | None = unlisted[-1] if unlisted else None

    @property
    def levels(self) -> tuple[LevelInfo, ...]:
        return tuple(self._levels)

    def parse(self, level_name: str) -> LevelInfo:
        """Resolve a level name or alias into its LevelInfo."""
        key = level_name.strip().upper()
        key = self._aliases.get(key, key)
        if key not in self._by_name:
            valid = ", ".join(lvl.name for lvl in self._levels)
            raise ValueError(f"Unknown level {level_name!r}. Valid levels: {valid}")
        return self._by_name[key]

    def matches(self, level_name: str, export_filter: ExportFilter) -> bool:
        """Check whether an entry's level satisfies the export filter."""
        lvl = self.parse(level_name)

        if export_filter.levels:
            allowed = {self.parse(item).name for item in export_filter.levels}
            return lvl.name in allowed

        if lvl.is_unlisted:
            if export_filter.min_level is not None:
                min_lvl = self.parse(export_filter.min_level)
                if min_lvl.is_unlisted:
                    return True
            if not export_filter.include_unlisted:
                return False
            if export_filter.max_level is not None:
                max_lvl = self.parse(export_filter.max_level)
                return lvl.rank <= max_lvl.rank
            return True

        if export_filter.min_level is not None:
            min_lvl = self.parse(export_filter.min_level)
            if lvl.rank < min_lvl.rank:
                return False

        if export_filter.max_level is not None:
            max_lvl = self.parse(export_filter.max_level)
            if lvl.rank > max_lvl.rank:
                return False

        return True


@dataclass
class SourceDocument:
    """Raw document ingested from a local or remote source."""

    doc_id: str
    source_type: str
    source_group: str
    uri: str
    lang: str
    content_hash: str
    raw_text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None


@dataclass
class ExtractedTerm:
    """A single word, compound, or multi-word phrase extracted from text."""

    term: str
    reading: str
    term_type: TermType
    pos: str
    frequency: int = 1
    sample_sentence: str = ""
    name_signal_count: int = 0


@dataclass
class LexiconEntry:
    """Dictionary definition and proficiency classification for a term."""

    lang: str
    term: str
    reading: str
    definition: str
    level: str
    level_rank: int
    in_dictionary: bool = True
    is_proper_name: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExportFilter:
    """Filter and sorting options applied when exporting from the cache."""

    lang: str
    min_level: str | None = None
    max_level: str | None = None
    levels: list[str] | None = None
    include_unlisted: bool = True
    min_frequency: int = 1
    min_doc_count: int = 1
    min_source_groups: int = 1
    term_types: list[TermType] | None = None
    source_types: list[str] | None = None
    source_groups: list[str] | None = None
    filter_names: bool = True
    name_filter_strength: NameFilterStrength = "balanced"
    exclude_words: set[str] = field(default_factory=set)
    limit: int | None = None
    sort_by: SortOrder = "frequency_desc"
    shuffle: bool = False
    shuffle_seed: int | None = None
    include_reading_in_definition: bool = True
    include_sino_vietnamese: bool = True


@dataclass
class ExportRow:
    """Aggregated vocabulary row ready for export."""

    word: str
    definition: str
    reading: str
    level: str
    level_rank: int
    term_type: str
    total_frequency: int
    doc_count: int
    raw_definition: str = ""
    extra_fields: dict[str, str] = field(default_factory=dict)

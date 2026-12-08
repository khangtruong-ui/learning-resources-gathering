"""Core abstractions, caching, registry, and pipeline."""

from vocab_gatherer.core.cache import DEFAULT_CACHE_PATH, VocabCache
from vocab_gatherer.core.interfaces import LanguageProcessor, SourceIngestor, VocabExporter
from vocab_gatherer.core.models import (
    ExtractedTerm,
    ExportFilter,
    ExportRow,
    LevelInfo,
    LevelScale,
    LexiconEntry,
    SourceDocument,
)
from vocab_gatherer.core.pipeline import IngestSummary, ProcessSummary, VocabPipeline
from vocab_gatherer.core.registry import Registry, get_default_registry

__all__ = [
    "DEFAULT_CACHE_PATH",
    "ExportFilter",
    "ExportRow",
    "ExtractedTerm",
    "IngestSummary",
    "LanguageProcessor",
    "LevelInfo",
    "LevelScale",
    "LexiconEntry",
    "ProcessSummary",
    "Registry",
    "SourceDocument",
    "SourceIngestor",
    "VocabCache",
    "VocabExporter",
    "VocabPipeline",
    "get_default_registry",
]

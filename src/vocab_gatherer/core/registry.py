"""Plugin registry for languages, source ingestors, and exporters."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from vocab_gatherer.core.interfaces import LanguageProcessor, SourceIngestor, VocabExporter

LanguageFactory = Callable[..., LanguageProcessor]


class Registry:
    """Central registry decoupling the pipeline from concrete plugins."""

    def __init__(self) -> None:
        self._languages: dict[str, LanguageFactory] = {}
        self._language_aliases: dict[str, str] = {}
        self._language_meta: dict[str, str] = {}
        self._ingestors: list[SourceIngestor] = []
        self._exporters: dict[str, VocabExporter] = {}

    def register_language(
        self,
        code: str,
        factory: LanguageFactory,
        *,
        name: str = "",
        aliases: tuple[str, ...] = (),
    ) -> None:
        canonical = code.strip().lower()
        self._languages[canonical] = factory
        self._language_meta[canonical] = name or canonical
        self._language_aliases[canonical] = canonical
        for alias in aliases:
            self._language_aliases[alias.strip().lower()] = canonical

    def resolve_language_code(self, code_or_alias: str) -> str:
        key = code_or_alias.strip().lower()
        if key not in self._language_aliases:
            supported = ", ".join(sorted(self._languages))
            raise ValueError(f"Unsupported language {code_or_alias!r}. Supported: {supported}")
        return self._language_aliases[key]

    def create_language_processor(self, code_or_alias: str, **kwargs: Any) -> LanguageProcessor:
        canonical = self.resolve_language_code(code_or_alias)
        return self._languages[canonical](**kwargs)

    def list_languages(self) -> list[tuple[str, str, tuple[str, ...]]]:
        result: list[tuple[str, str, tuple[str, ...]]] = []
        for canonical in sorted(self._languages):
            aliases = tuple(
                sorted(k for k, v in self._language_aliases.items() if v == canonical and k != canonical)
            )
            result.append((canonical, self._language_meta[canonical], aliases))
        return result

    def register_ingestor(self, ingestor: SourceIngestor) -> None:
        self._ingestors.append(ingestor)

    def get_ingestor(self, target: str) -> SourceIngestor:
        for ingestor in self._ingestors:
            if ingestor.can_handle(target):
                return ingestor
        raise ValueError(f"No source ingestor found for target: {target!r}")

    def register_exporter(self, exporter: VocabExporter) -> None:
        self._exporters[exporter.name.lower()] = exporter

    def get_exporter(self, name: str) -> VocabExporter:
        key = name.strip().lower()
        if key not in self._exporters:
            available = ", ".join(sorted(self._exporters))
            raise ValueError(f"Unknown exporter {name!r}. Available: {available}")
        return self._exporters[key]


def get_default_registry() -> Registry:
    """Build a Registry populated with all built-in ingestors, languages, and exporters."""
    from vocab_gatherer.exporters.csv_exporter import HeaderlessCsvExporter
    from vocab_gatherer.languages.japanese import create_japanese_processor
    from vocab_gatherer.sources.local_folder import LocalFolderIngestor
    from vocab_gatherer.sources.youtube import YouTubeIngestor

    registry = Registry()

    # Order matters: check specific URLs before local path fallback
    registry.register_ingestor(YouTubeIngestor())
    registry.register_ingestor(LocalFolderIngestor())

    registry.register_language(
        "ja",
        create_japanese_processor,
        name="Japanese",
        aliases=("jp", "jpn", "jap", "japanese"),
    )

    registry.register_exporter(HeaderlessCsvExporter())
    return registry

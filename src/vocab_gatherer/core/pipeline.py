"""Orchestration pipeline coordinating ingestion, processing, and export."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vocab_gatherer.core.cache import VocabCache
from vocab_gatherer.core.models import ExportFilter
from vocab_gatherer.core.registry import Registry


@dataclass
class IngestSummary:
    total_seen: int = 0
    succeeded: int = 0
    failed: int = 0


@dataclass
class ProcessSummary:
    documents_processed: int = 0
    term_records_written: int = 0
    lexicon_entries_added: int = 0


class VocabPipeline:
    """High-level cached pipeline connecting sources, language processors, and exporters."""

    def __init__(self, cache: VocabCache, registry: Registry) -> None:
        self.cache = cache
        self.registry = registry

    def ingest(
        self,
        targets: list[str],
        lang: str,
        *,
        on_document: Callable[[str, str], None] | None = None,
        **source_options: Any,
    ) -> IngestSummary:
        canonical_lang = self.registry.resolve_language_code(lang)
        summary = IngestSummary()

        for target in targets:
            ingestor = self.registry.get_ingestor(target)
            for doc in ingestor.ingest(target, canonical_lang, self.cache, **source_options):
                self.cache.upsert_document(doc)
                summary.total_seen += 1
                if doc.status == "ok":
                    summary.succeeded += 1
                else:
                    summary.failed += 1
                if on_document is not None:
                    on_document(doc.doc_id, doc.status)

        return summary

    def process(
        self,
        lang: str,
        *,
        force_reprocess: bool = False,
        refresh_lexicon: bool = False,
        on_document: Callable[[str, int], None] | None = None,
        **processor_options: Any,
    ) -> ProcessSummary:
        canonical_lang = self.registry.resolve_language_code(lang)
        processor = self.registry.create_language_processor(
            canonical_lang, **processor_options
        )
        summary = ProcessSummary()

        docs = self.cache.iter_unprocessed_documents(canonical_lang, force=force_reprocess)
        for doc in docs:
            terms = processor.extract_terms(doc.raw_text)
            self.cache.replace_doc_terms(
                doc.doc_id, canonical_lang, terms, doc.content_hash
            )
            summary.documents_processed += 1
            summary.term_records_written += len(terms)
            if on_document is not None:
                on_document(doc.doc_id, len(terms))

        if refresh_lexicon:
            self.cache.clear_lexicon(canonical_lang)

        missing = self.cache.get_missing_lexicon_terms(canonical_lang)
        if missing:
            entries = [
                processor.lookup_and_classify(term, reading)
                for term, reading in missing
            ]
            self.cache.upsert_lexicon_entries(entries)
            summary.lexicon_entries_added = len(entries)

        return summary

    def export(
        self,
        export_filter: ExportFilter,
        output_path: Path,
        *,
        exporter_name: str = "csv",
        **processor_and_exporter_options: Any,
    ) -> int:
        canonical_lang = self.registry.resolve_language_code(export_filter.lang)
        export_filter.lang = canonical_lang

        processor_opts = {}
        if "custom_level_file" in processor_and_exporter_options:
            processor_opts["custom_level_file"] = processor_and_exporter_options.pop(
                "custom_level_file"
            )

        processor = self.registry.create_language_processor(
            canonical_lang, **processor_opts
        )
        preset = processor_and_exporter_options.pop("preset", None)
        columns = processor_and_exporter_options.pop("columns", None)

        presets = processor.export_presets()
        supported = set(processor.supported_export_columns())

        if preset is not None and columns is not None:
            raise ValueError("Specify either 'preset' or 'columns', not both.")

        resolved_columns: tuple[str, ...]
        if preset is not None:
            preset_key = str(preset).strip().lower()
            if preset_key not in presets:
                avail = ", ".join(sorted(presets))
                raise ValueError(
                    f"Unknown preset {preset!r} for {canonical_lang}. Available: {avail}"
                )
            resolved_columns = presets[preset_key]
        elif columns is not None:
            resolved_columns = tuple(str(c).strip().lower() for c in columns if str(c).strip())
            if not resolved_columns:
                raise ValueError("At least one export column must be specified.")
            invalid = [c for c in resolved_columns if c not in supported]
            if invalid:
                raise ValueError(
                    f"Unsupported export column(s) {invalid} for {canonical_lang}. "
                    f"Supported: {', '.join(sorted(supported))}"
                )
        else:
            resolved_columns = presets.get("default", ("word", "definition"))

        exporter = self.registry.get_exporter(exporter_name)
        rows = self.cache.query_vocab(export_filter, processor)
        return exporter.export(
            rows,
            output_path,
            columns=resolved_columns,
            **processor_and_exporter_options,
        )

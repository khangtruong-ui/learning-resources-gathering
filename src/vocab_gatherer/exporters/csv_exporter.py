"""Headerless (and configurable-column) CSV exporter."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from vocab_gatherer.core.interfaces import VocabExporter
from vocab_gatherer.core.models import ExportRow


def _cell_value(row: ExportRow, column: str) -> str:
    if column == "word":
        raw = row.word
    elif column == "definition":
        raw = row.definition
    elif column == "meaning":
        raw = row.raw_definition or row.definition
    elif column == "reading":
        raw = row.reading
    elif column == "level":
        raw = row.level
    elif column == "type":
        raw = row.term_type
    elif column == "freq":
        raw = str(row.total_frequency)
    else:
        raw = row.extra_fields.get(column, "")
    return " ".join(raw.split())


class HeaderlessCsvExporter(VocabExporter):
    """Exports vocabulary as CSV (default: 2 headerless columns word, definition)."""

    name = "csv"

    def export(
        self,
        rows: Iterable[ExportRow],
        output_path: Path,
        **options: Any,
    ) -> int:
        include_bom: bool = bool(options.get("bom", False))
        include_header: bool = bool(options.get("include_header", False))
        columns: Sequence[str] = tuple(options.get("columns") or ("word", "definition"))
        encoding = "utf-8-sig" if include_bom else "utf-8"

        output_path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with output_path.open("w", encoding=encoding, newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            if include_header:
                writer.writerow(list(columns))
            for row in rows:
                word = row.word.strip()
                base_def = " ".join((row.raw_definition or row.definition).split())
                if not word or not base_def:
                    continue
                writer.writerow([_cell_value(row, col) for col in columns])
                count += 1
        return count

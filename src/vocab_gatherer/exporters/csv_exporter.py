"""Headerless 2-column CSV exporter (word, definition)."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from vocab_gatherer.core.interfaces import VocabExporter
from vocab_gatherer.core.models import ExportRow


class HeaderlessCsvExporter(VocabExporter):
    """Exports vocabulary as a headerless 2-column CSV: scraped_word, definition."""

    name = "csv"

    def export(
        self,
        rows: Iterable[ExportRow],
        output_path: Path,
        **options: Any,
    ) -> int:
        include_bom: bool = bool(options.get("bom", False))
        encoding = "utf-8-sig" if include_bom else "utf-8"

        output_path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with output_path.open("w", encoding=encoding, newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            for row in rows:
                word = row.word.strip()
                definition = " ".join(row.definition.split())
                if not word or not definition:
                    continue
                writer.writerow([word, definition])
                count += 1
        return count

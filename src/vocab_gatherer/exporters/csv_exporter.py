"""Headerless (and configurable-column / sharded) CSV exporter."""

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


def resolve_shard_target(output_path: Path) -> tuple[Path, str]:
    """Return (shard_dir, filename_prefix) for sharded CSV output."""
    if output_path.suffix.lower() == ".csv":
        return output_path.parent / output_path.stem, output_path.stem
    return output_path, output_path.name


class HeaderlessCsvExporter(VocabExporter):
    """Exports vocabulary as CSV (single file or N-row shards in a folder)."""

    name = "csv"

    def _write_csv(
        self,
        path: Path,
        rows: Sequence[list[str]],
        *,
        columns: Sequence[str],
        include_header: bool,
        encoding: str,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding=encoding, newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            if include_header:
                writer.writerow(list(columns))
            writer.writerows(rows)

    def export(
        self,
        rows: Iterable[ExportRow],
        output_path: Path,
        **options: Any,
    ) -> int:
        include_bom: bool = bool(options.get("bom", False))
        include_header: bool = bool(options.get("include_header", False))
        columns: Sequence[str] = tuple(options.get("columns") or ("word", "definition"))
        raw_shard_size = options.get("shard_size")
        shard_size: int | None = (
            int(raw_shard_size) if raw_shard_size is not None and int(raw_shard_size) > 0 else None
        )
        encoding = "utf-8-sig" if include_bom else "utf-8"

        formatted_rows: list[list[str]] = []
        for row in rows:
            word = row.word.strip()
            base_def = " ".join((row.raw_definition or row.definition).split())
            if not word or not base_def:
                continue
            formatted_rows.append([_cell_value(row, col) for col in columns])

        if shard_size is None:
            self._write_csv(
                output_path,
                formatted_rows,
                columns=columns,
                include_header=include_header,
                encoding=encoding,
            )
            return len(formatted_rows)

        shard_dir, prefix = resolve_shard_target(output_path)
        shard_dir.mkdir(parents=True, exist_ok=True)
        for stale in shard_dir.glob(f"{prefix}_*.csv"):
            stale.unlink()

        if not formatted_rows:
            return 0

        for shard_idx, start in enumerate(range(0, len(formatted_rows), shard_size), start=1):
            chunk = formatted_rows[start : start + shard_size]
            shard_path = shard_dir / f"{prefix}_{shard_idx:03d}.csv"
            self._write_csv(
                shard_path,
                chunk,
                columns=columns,
                include_header=include_header,
                encoding=encoding,
            )
        return len(formatted_rows)

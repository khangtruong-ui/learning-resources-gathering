"""Tests for the headerless 2-column CSV exporter."""

from __future__ import annotations

import csv
from pathlib import Path

from vocab_gatherer.core.models import ExportRow
from vocab_gatherer.exporters.csv_exporter import HeaderlessCsvExporter


def test_headerless_two_column_csv_escaping(tmp_path: Path) -> None:
    out = tmp_path / "out.csv"
    exporter = HeaderlessCsvExporter()
    rows = [
        ExportRow("現像", '[げんぞう] developing (film), "darkroom"', "げんぞう", "N1", 5, "word", 3, 1),
        ExportRow("拍車をかける", "[はくしゃをかける] to spur (on); to expedite", "はくしゃをかける", "BEYOND_N1", 6, "phrase", 2, 1),
        ExportRow("", "ignored empty word", "", "N1", 5, "word", 1, 1),
        ExportRow("空定義", "   ", "", "N1", 5, "word", 1, 1),
    ]
    written = exporter.export(rows, out)
    assert written == 2

    with out.open("r", encoding="utf-8", newline="") as fh:
        parsed = list(csv.reader(fh))

    assert len(parsed) == 2
    assert all(len(r) == 2 for r in parsed)
    assert parsed[0][0] == "現像"
    assert '"darkroom"' in parsed[0][1]
    assert parsed[1][0] == "拍車をかける"

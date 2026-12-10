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


def test_custom_columns_with_optional_kanji_and_header(tmp_path: Path) -> None:
    out = tmp_path / "romaji.csv"
    exporter = HeaderlessCsvExporter()
    rows = [
        ExportRow(
            word="魔法",
            definition="[まほう] magic",
            reading="まほう",
            level="N2",
            level_rank=4,
            term_type="word",
            total_frequency=5,
            doc_count=1,
            raw_definition="magic",
            extra_fields={"romaji": "mahou", "kanji": "魔法", "kana": "まほう"},
        ),
        ExportRow(
            word="ヒロイン",
            definition="heroine",
            reading="ヒロイン",
            level="BEYOND_N1",
            level_rank=6,
            term_type="word",
            total_frequency=4,
            doc_count=1,
            raw_definition="heroine",
            extra_fields={"romaji": "hiroin", "kanji": "", "kana": "ヒロイン"},
        ),
    ]
    written = exporter.export(
        rows,
        out,
        columns=("romaji", "kanji", "meaning"),
        include_header=True,
    )
    assert written == 2

    with out.open("r", encoding="utf-8", newline="") as fh:
        parsed = list(csv.reader(fh))

    assert parsed == [
        ["romaji", "kanji", "meaning"],
        ["mahou", "魔法", "magic"],
        ["hiroin", "", "heroine"],
    ]


def test_sharded_csv_export_splits_into_folder_and_cleans_stale_shards(
    tmp_path: Path,
) -> None:
    exporter = HeaderlessCsvExporter()
    rows = [
        ExportRow(f"語{i}", f"def {i}", "", "N1", 5, "word", i, 1)
        for i in range(1, 6)
    ]
    shard_folder = tmp_path / "vocab_out"
    shard_folder.mkdir()
    stale = shard_folder / "vocab_out_999.csv"
    stale.write_text("old,stale\n", encoding="utf-8")

    written = exporter.export(rows, shard_folder, shard_size=2)
    assert written == 5
    assert not stale.exists()

    shard_files = sorted(shard_folder.glob("vocab_out_*.csv"))
    assert [p.name for p in shard_files] == [
        "vocab_out_001.csv",
        "vocab_out_002.csv",
        "vocab_out_003.csv",
    ]
    counts = [len(list(csv.reader(p.open(encoding="utf-8")))) for p in shard_files]
    assert counts == [2, 2, 1]

    # Passing a .csv path also maps cleanly to parent/stem folder
    csv_target = tmp_path / "by_stem.csv"
    written2 = exporter.export(rows, csv_target, shard_size=3, include_header=True)
    assert written2 == 5
    stem_shards = sorted((tmp_path / "by_stem").glob("by_stem_*.csv"))
    assert [p.name for p in stem_shards] == ["by_stem_001.csv", "by_stem_002.csv"]
    first_rows = list(csv.reader(stem_shards[0].open(encoding="utf-8")))
    assert first_rows[0] == ["word", "definition"]
    assert len(first_rows) == 4  # header + 3 data rows

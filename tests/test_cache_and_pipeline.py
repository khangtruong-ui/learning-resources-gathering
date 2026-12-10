"""Tests for two-stage caching (process once, export at customizable levels later)."""

from __future__ import annotations

import csv
from pathlib import Path

from vocab_gatherer.core.cache import VocabCache
from vocab_gatherer.core.models import ExportFilter
from vocab_gatherer.core.pipeline import VocabPipeline
from vocab_gatherer.core.registry import get_default_registry


def test_process_once_export_multiple_levels(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "sample.txt").write_text(
        "毎日ご飯を食べる。写真屋で現像する。機密情報を保護する。研究に拍車をかけた。",
        encoding="utf-8",
    )

    registry = get_default_registry()
    with VocabCache(tmp_path / "cache.sqlite") as cache:
        pipeline = VocabPipeline(cache, registry)
        ingest_res = pipeline.ingest([str(docs_dir)], "ja")
        assert ingest_res.succeeded == 1

        proc_res = pipeline.process("ja")
        assert proc_res.documents_processed == 1
        assert proc_res.lexicon_entries_added > 0

        # Re-processing without changes does 0 work
        proc_again = pipeline.process("ja")
        assert proc_again.documents_processed == 0

        # Export N2+ (includes N2, N1, BEYOND_N1)
        out_n2 = tmp_path / "n2_plus.csv"
        cnt_n2 = pipeline.export(
            ExportFilter(lang="ja", min_level="N2", include_unlisted=True),
            out_n2,
        )
        assert cnt_n2 >= 2
        with out_n2.open("r", encoding="utf-8") as fh:
            rows_n2 = list(csv.reader(fh))
        words_n2 = {r[0] for r in rows_n2}
        assert "食べる" not in words_n2
        assert "現像" in words_n2
        assert "機密情報" in words_n2

        # Export strict N1 only from same cache without reprocessing
        out_n1 = tmp_path / "n1_only.csv"
        pipeline.export(
            ExportFilter(lang="ja", min_level="N1", include_unlisted=False),
            out_n1,
        )
        with out_n1.open("r", encoding="utf-8") as fh:
            rows_n1 = list(csv.reader(fh))
        words_n1 = {r[0] for r in rows_n1}
        assert "現像" in words_n1
        assert "食べる" not in words_n1


def test_name_filtering_and_romaji_presets_from_cache(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "story.txt").write_text(
        "温水君と焼塩さんとメロディ様とアクア様とシエスタさんが魔法とヒロインを語った。"
        "温水君と焼塩さんとシエスタさんは魔法を唱えた。",
        encoding="utf-8",
    )

    registry = get_default_registry()
    with VocabCache(tmp_path / "cache.sqlite") as cache:
        pipeline = VocabPipeline(cache, registry)
        pipeline.ingest([str(docs_dir)], "ja")
        pipeline.process("ja")

        # Default balanced name filtering removes character names while keeping real words
        out_filtered = tmp_path / "filtered.csv"
        pipeline.export(
            ExportFilter(lang="ja", min_level="N2", filter_names=True, name_filter_strength="balanced"),
            out_filtered,
        )
        with out_filtered.open("r", encoding="utf-8") as fh:
            filtered_words = {r[0] for r in csv.reader(fh)}
        for name in ("温水", "焼塩", "メロディ", "アクア", "シエスタ"):
            assert name not in filtered_words
        assert "魔法" in filtered_words
        assert "ヒロイン" in filtered_words

        # --no-filter-names restores them from the same cache without reprocessing
        out_unfiltered = tmp_path / "unfiltered.csv"
        pipeline.export(
            ExportFilter(lang="ja", min_level="N2", filter_names=False),
            out_unfiltered,
        )
        with out_unfiltered.open("r", encoding="utf-8") as fh:
            unfiltered_words = {r[0] for r in csv.reader(fh)}
        assert "温水" in unfiltered_words
        assert "メロディ" in unfiltered_words

        # --exclude removes explicit words
        out_excluded = tmp_path / "excluded.csv"
        pipeline.export(
            ExportFilter(lang="ja", min_level="N2", exclude_words={"ヒロイン"}),
            out_excluded,
        )
        with out_excluded.open("r", encoding="utf-8") as fh:
            excluded_words = {r[0] for r in csv.reader(fh)}
        assert "ヒロイン" not in excluded_words

        # Romaji + optional kanji + meaning preset
        out_romaji = tmp_path / "romaji.csv"
        pipeline.export(
            ExportFilter(lang="ja", min_level="N2"),
            out_romaji,
            preset="romaji",
        )
        with out_romaji.open("r", encoding="utf-8") as fh:
            romaji_rows = list(csv.reader(fh))
        assert all(len(r) == 3 for r in romaji_rows)
        by_romaji = {r[0]: r for r in romaji_rows}
        assert by_romaji["mahou"][1] == "魔法"
        assert "magic" in by_romaji["mahou"][2]
        assert by_romaji["hiroin"][1] == ""  # optional kanji empty for katakana word
        assert "heroine" in by_romaji["hiroin"][2]

        # Custom 2-column romaji,meaning
        out_romaji_only = tmp_path / "romaji_only.csv"
        pipeline.export(
            ExportFilter(lang="ja", min_level="N2"),
            out_romaji_only,
            columns=("romaji", "meaning"),
        )
        with out_romaji_only.open("r", encoding="utf-8") as fh:
            romaji_only_rows = list(csv.reader(fh))
        assert all(len(r) == 2 for r in romaji_only_rows)


def test_deterministic_shuffle_and_sharded_pipeline_export(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "sample.txt").write_text(
        "現像、魔法、屋敷、貴族、伯爵、視線、呟く、扉、使用人、幹部。",
        encoding="utf-8",
    )

    registry = get_default_registry()
    with VocabCache(tmp_path / "cache.sqlite") as cache:
        pipeline = VocabPipeline(cache, registry)
        pipeline.ingest([str(docs_dir)], "ja")
        pipeline.process("ja")

        out_a = tmp_path / "sharded_a"
        out_b = tmp_path / "sharded_b"
        cnt_a = pipeline.export(
            ExportFilter(lang="ja", min_level="N2", shuffle=True, shuffle_seed=42),
            out_a,
            shard_size=3,
        )
        cnt_b = pipeline.export(
            ExportFilter(lang="ja", min_level="N2", shuffle=True, shuffle_seed=42),
            out_b,
            shard_size=3,
        )
        assert cnt_a == cnt_b and cnt_a >= 7

        shards_a = sorted(out_a.glob("sharded_a_*.csv"))
        shards_b = sorted(out_b.glob("sharded_b_*.csv"))
        assert len(shards_a) == len(shards_b) >= 3

        rows_a = [row for p in shards_a for row in csv.reader(p.open(encoding="utf-8"))]
        rows_b = [row for p in shards_b for row in csv.reader(p.open(encoding="utf-8"))]
        assert rows_a == rows_b  # deterministic with same seed

        out_sorted = tmp_path / "sorted.csv"
        pipeline.export(
            ExportFilter(lang="ja", min_level="N2", shuffle=False),
            out_sorted,
        )
        rows_sorted = list(csv.reader(out_sorted.open(encoding="utf-8")))
        assert rows_a != rows_sorted
        assert {r[0] for r in rows_a} == {r[0] for r in rows_sorted}

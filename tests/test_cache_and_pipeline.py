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

"""Tests for Sino-Vietnamese (Han-Viet) lookups, Japanese formatting, and enrich-csv."""

from __future__ import annotations

import csv
from pathlib import Path

from typer.testing import CliRunner

from vocab_gatherer.cli import app
from vocab_gatherer.core.models import LexiconEntry
from vocab_gatherer.languages.japanese import JapaneseProcessor
from vocab_gatherer.shared.sino_vietnamese import get_sino_vietnamese_lookup


def test_sino_vietnamese_japanese_and_chinese_disambiguation() -> None:
    sv = get_sino_vietnamese_lookup()

    assert sv.lookup_word("魔法") == "MA PHÁP"
    assert sv.lookup_word("貴族") == "QUÝ TỘC"
    assert sv.lookup_word("人々") == "NHÂN NHÂN"
    assert sv.lookup_word("生まれ変わり") == "SINH BIẾN"
    assert sv.lookup_word("ヒロイン") == ""

    # Chinese polyphonic disambiguation via pinyin hints
    assert sv.lookup_word("爱好", pinyin_hint="ài hào - hobby") == "ÁI HIẾU"
    assert sv.lookup_word("流行", pinyin_hint="liú xíng - popular") == "LƯU HÀNH"
    assert sv.lookup_word("银行", pinyin_hint="yínháng - bank") == "NGÂN HÀNG"
    assert sv.lookup_word("办公室", pinyin_hint="bàn gōng shì - office") == "BIỆN CÔNG THẤT"


def test_japanese_format_definition_and_sino_vn_column() -> None:
    proc = JapaneseProcessor()
    entry = LexiconEntry(
        lang="ja",
        term="魔法",
        reading="まほう",
        definition="magic; witchcraft",
        level="BEYOND_N1",
        level_rank=6,
    )
    assert proc.format_definition(entry, include_reading=True, include_sino_vietnamese=True) == (
        "[まほう] (MA PHÁP) magic; witchcraft"
    )
    assert proc.format_definition(entry, include_reading=False, include_sino_vietnamese=True) == (
        "(MA PHÁP) magic; witchcraft"
    )
    assert proc.format_definition(entry, include_reading=True, include_sino_vietnamese=False) == (
        "[まほう] magic; witchcraft"
    )

    fields = proc.extra_export_fields(entry)
    assert fields["sino_vn"] == "MA PHÁP"
    assert fields["romaji"] == "mahou"
    assert fields["kanji"] == "魔法"

    kana_entry = LexiconEntry(
        lang="ja",
        term="ヒロイン",
        reading="ヒロイン",
        definition="heroine",
        level="BEYOND_N1",
        level_rank=6,
    )
    assert proc.format_definition(kana_entry, include_reading=True, include_sino_vietnamese=True) == "heroine"
    assert proc.extra_export_fields(kana_entry)["sino_vn"] == ""


def test_enrich_csv_messy_input_sharding_and_delete(tmp_path: Path) -> None:
    src = tmp_path / "messy.csv"
    src.write_text(
        "\ufeff"
        "流行,liú xíng - popular\r\n"
        "银行,yínháng - bank\r\n"
        "邻居,línjū\r\n"
        "neighbor\r\n"
        "报名,bào míng - to sign up, register\r\n"
        "件,jiàn\r\n"
        "(measure word for shirts, dresses, etc.)\r\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "enriched"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "enrich-csv",
            str(src),
            "-o",
            str(out_dir),
            "--shard-size",
            "3",
            "--shuffle",
            "--seed",
            "42",
            "--delete-input",
        ],
    )
    assert res.exit_code == 0, res.output
    assert not src.exists()

    shards = sorted(out_dir.glob("enriched_*.csv"))
    assert [p.name for p in shards] == ["enriched_001.csv", "enriched_002.csv"]

    rows = [r for p in shards for r in csv.reader(p.open(encoding="utf-8"))]
    assert len(rows) == 5
    assert all(len(r) == 2 for r in rows)

    by_word = dict(rows)
    assert by_word["流行"].startswith("(LƯU HÀNH) ")
    assert by_word["银行"].startswith("(NGÂN HÀNG) ")
    assert by_word["邻居"].startswith("(LÂN CƯ) ") and "neighbor" in by_word["邻居"]
    assert by_word["报名"].startswith("(BÁO DANH) ") and "register" in by_word["报名"]
    assert by_word["件"].startswith("(KIỆN) ") and "measure word" in by_word["件"]

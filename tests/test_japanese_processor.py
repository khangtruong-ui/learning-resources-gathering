"""Tests for Japanese morphological extraction, compound/phrase handling, and JLPT levels."""

from __future__ import annotations

import pytest

from vocab_gatherer.core.models import ExportFilter
from vocab_gatherer.languages.japanese import JapaneseProcessor


@pytest.fixture(scope="module")
def jp_processor() -> JapaneseProcessor:
    proc = JapaneseProcessor()
    # Warm up once per module
    proc.extract_terms("テスト")
    return proc


def test_extracts_words_compounds_and_phrases(jp_processor: JapaneseProcessor) -> None:
    sample = (
        "佐藤は機密情報を守り、研究に拍車をかけた。"
        "しかし問題が山積し、ついに手に負えなくなった。現像も進める。"
    )
    terms = jp_processor.extract_terms(sample)
    by_term = {t.term: t for t in terms}

    # Proper noun excluded
    assert "佐藤" not in by_term

    # Compound word (Mode C)
    assert "機密情報" in by_term
    assert by_term["機密情報"].term_type == "compound"

    # Conjugated idioms / phrases normalized to dictionary form
    assert "拍車をかける" in by_term
    assert by_term["拍車をかける"].term_type == "phrase"

    assert "手に負えない" in by_term
    assert by_term["手に負えない"].term_type == "phrase"

    # Single word
    assert "現像" in by_term


def test_excludes_grammatical_glue_and_classifies_kana_homographs(
    jp_processor: JapaneseProcessor,
) -> None:
    sample = "それは本当というわけではない。彼がしている研究に拍車をかけたじゃない。"
    terms = jp_processor.extract_terms(sample)
    by_term = {t.term: t for t in terms}

    for glue in ("という", "ではない", "じゃない", "してい"):
        assert glue not in by_term

    assert "拍車をかける" in by_term

    iu = jp_processor.lookup_and_classify("いう")
    assert iu.level == "N5"
    assert "to say" in iu.definition

    toki = jp_processor.lookup_and_classify("時")
    assert toki.level == "N5"


def test_jlpt_classification_and_filtering(jp_processor: JapaneseProcessor) -> None:
    eat = jp_processor.lookup_and_classify("食べる")
    assert eat.level == "N5"
    assert eat.in_dictionary is True

    dev = jp_processor.lookup_and_classify("現像")
    assert dev.level == "N1"
    assert dev.in_dictionary is True

    compound = jp_processor.lookup_and_classify("機密情報")
    assert compound.in_dictionary is True
    assert compound.level_rank >= 5  # N1 or BEYOND_N1

    f_n2 = ExportFilter(lang="ja", min_level="N2", include_unlisted=True)
    assert not jp_processor.level_scale.matches(eat.level, f_n2)
    assert jp_processor.level_scale.matches(dev.level, f_n2)
    assert jp_processor.level_scale.matches(compound.level, f_n2)

    f_n1_strict = ExportFilter(lang="ja", min_level="N1", include_unlisted=False)
    assert jp_processor.level_scale.matches("N1", f_n1_strict)
    assert not jp_processor.level_scale.matches("N2", f_n1_strict)
    assert not jp_processor.level_scale.matches("BEYOND_N1", f_n1_strict)

"""Tests for Modified Hepburn Kana-to-Romaji conversion."""

from __future__ import annotations

import pytest

from vocab_gatherer.languages.japanese.romaji import kana_to_romaji


@pytest.mark.parametrize(
    ("kana", "expected"),
    [
        ("まほう", "mahou"),
        ("げんぞう", "genzou"),
        ("しゅっせ", "shusse"),
        ("まっちゃ", "matcha"),
        ("しんい", "shin'i"),
        ("ほんや", "hon'ya"),
        ("かんたん", "kantan"),
        ("ティーカップ", "tiikappu"),
        ("コードネーム", "koodoneemu"),
        ("ハッピーエンド", "happiiendo"),
        ("シエスタ", "shiesuta"),
        ("ファックス", "fakkusu"),
        ("はくしゃをかける", "hakushaokakeru"),
        ("スイッチがはいる", "suitchigahairu"),
    ],
)
def test_kana_to_romaji(kana: str, expected: str) -> None:
    assert kana_to_romaji(kana) == expected

"""Japanese LanguageProcessor plugin tying together extraction, JMdict, and JLPT levels."""

from __future__ import annotations

from pathlib import Path

from vocab_gatherer.core.interfaces import LanguageProcessor
from vocab_gatherer.core.models import ExtractedTerm, LexiconEntry
from vocab_gatherer.languages.japanese.dictionary import (
    JMdictStore,
    has_kanji,
    is_katakana_only,
    katakana_to_hiragana,
)
from vocab_gatherer.languages.japanese.jlpt import (
    JAPANESE_LEVEL_SCALE,
    JLPTClassifier,
)
from vocab_gatherer.languages.japanese.romaji import kana_to_romaji
from vocab_gatherer.languages.japanese.tokenizer import JapaneseExtractor


class JapaneseProcessor(LanguageProcessor):
    """Extracts and classifies Japanese vocabulary (words, compounds, phrases)."""

    code = "ja"
    aliases = ("jp", "jpn", "jap", "japanese")
    name = "Japanese"
    level_scale = JAPANESE_LEVEL_SCALE

    def __init__(
        self,
        *,
        jmdict_db_path: Path | None = None,
        jlpt_data_path: Path | None = None,
        custom_level_file: Path | None = None,
    ) -> None:
        self._jmdict_db_path = jmdict_db_path
        self._jlpt_data_path = jlpt_data_path
        self._custom_level_file = custom_level_file

        self._jmdict: JMdictStore | None = None
        self._jlpt: JLPTClassifier | None = None
        self._extractor: JapaneseExtractor | None = None

    def _ensure_loaded(self) -> None:
        if self._jmdict is None:
            self._jmdict = JMdictStore(self._jmdict_db_path)
            self._jlpt = JLPTClassifier(
                self._jmdict,
                data_path=self._jlpt_data_path,
                custom_level_file=self._custom_level_file,
            )
            self._extractor = JapaneseExtractor(self._jmdict)

    def extract_terms(self, text: str) -> list[ExtractedTerm]:
        self._ensure_loaded()
        assert self._extractor is not None
        return self._extractor.extract(text)

    def lookup_and_classify(self, term: str, reading: str = "") -> LexiconEntry:
        self._ensure_loaded()
        assert self._jmdict is not None and self._jlpt is not None

        entry = self._jmdict.lookup(term, reading)
        if entry is not None:
            level_name, level_rank = self._jlpt.classify(term, entry_id=entry.idseq)
            definition = entry.format_glosses()
            resolved_reading = entry.primary_kana or katakana_to_hiragana(reading)
            return LexiconEntry(
                lang=self.code,
                term=term,
                reading=resolved_reading,
                definition=definition,
                level=level_name,
                level_rank=level_rank,
                in_dictionary=bool(definition),
                is_proper_name=(
                    level_name == "BEYOND_N1"
                    and not entry.has_priority
                    and self._jmdict.is_person_name_form(term)
                ),
                metadata={
                    "jmdict_idseq": entry.idseq,
                    "is_expression": entry.is_expression,
                    "is_usually_kana": entry.is_usually_kana,
                },
            )

        # Fallback to bundled JLPT list meaning if present
        fallback_def = self._jlpt.fallback_meaning(term)
        level_name, level_rank = self._jlpt.classify(term, entry_id=None)
        return LexiconEntry(
            lang=self.code,
            term=term,
            reading=katakana_to_hiragana(reading),
            definition=fallback_def,
            level=level_name,
            level_rank=level_rank,
            in_dictionary=bool(fallback_def),
            is_proper_name=(
                level_name == "BEYOND_N1" and self._jmdict.is_person_name_form(term)
            ),
            metadata={},
        )

    def format_definition(self, entry: LexiconEntry, include_reading: bool = True) -> str:
        """Include [reading] prefix only when term contains kanji and differs from reading."""
        if (
            include_reading
            and entry.reading
            and has_kanji(entry.term)
            and entry.reading != entry.term
        ):
            return f"[{entry.reading}] {entry.definition}"
        return entry.definition

    def supported_export_columns(self) -> tuple[str, ...]:
        return (
            "word",
            "definition",
            "meaning",
            "reading",
            "romaji",
            "kanji",
            "kana",
            "level",
            "type",
            "freq",
        )

    def export_presets(self) -> dict[str, tuple[str, ...]]:
        return {
            "default": ("word", "definition"),
            "romaji": ("romaji", "kanji", "meaning"),
            "romaji-only": ("romaji", "meaning"),
            "romaji-kana": ("romaji", "kana", "kanji", "meaning"),
        }

    def extra_export_fields(self, entry: LexiconEntry) -> dict[str, str]:
        kana = entry.reading or (entry.term if not has_kanji(entry.term) else "")
        romaji = kana_to_romaji(kana) if kana else ""
        kanji = entry.term if has_kanji(entry.term) else ""
        return {
            "romaji": romaji,
            "kanji": kanji,
            "kana": kana,
        }

    def is_likely_proper_name_burst(self, word: str) -> bool:
        return is_katakana_only(word)


def create_japanese_processor(**kwargs: object) -> JapaneseProcessor:
    """Factory used by the language registry."""
    return JapaneseProcessor(**kwargs)  # type: ignore[arg-type]

"""JLPT N5-N1 proficiency classification backed by bundled TSV + JMdict variant matching."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from vocab_gatherer.core.models import LevelInfo, LevelScale
from vocab_gatherer.languages.japanese.dictionary import (
    JMdictStore,
    has_kanji,
    katakana_to_hiragana,
)

DEFAULT_JLPT_DATA_PATH = Path(__file__).resolve().parent / "data" / "jlpt_vocab.tsv"

JAPANESE_LEVEL_SCALE = LevelScale(
    levels=[
        LevelInfo("N5", 1),
        LevelInfo("N4", 2),
        LevelInfo("N3", 3),
        LevelInfo("N2", 4),
        LevelInfo("N1", 5),
        LevelInfo("BEYOND_N1", 6, is_unlisted=True),
    ],
    aliases={
        "5": "N5",
        "4": "N4",
        "3": "N3",
        "2": "N2",
        "1": "N1",
        "BEYOND-N1": "BEYOND_N1",
        "UNLISTED": "BEYOND_N1",
        "ABOVE_N1": "BEYOND_N1",
    },
)


class JLPTClassifier:
    """Classifies Japanese words/phrases by JLPT level (N5..N1 or BEYOND_N1)."""

    def __init__(
        self,
        jmdict: JMdictStore,
        data_path: Path | None = None,
        custom_level_file: Path | None = None,
    ) -> None:
        self.jmdict = jmdict
        self.expr_ranks: dict[str, int] = {}
        self.expr_meanings: dict[str, str] = {}
        self.kana_only_ranks: dict[str, int] = {}
        self.entry_ranks: dict[int, int] = {}

        self._load_file(data_path or DEFAULT_JLPT_DATA_PATH, allow_override=False)
        if custom_level_file is not None:
            self._load_file(Path(custom_level_file), allow_override=True)

    def _load_file(self, path: Path, *, allow_override: bool) -> None:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            for row in reader:
                expr = (row.get("expression") or row.get("word") or "").strip()
                reading = (row.get("reading") or "").strip()
                level_str = (row.get("level") or "").strip()
                meaning = (row.get("meaning") or row.get("definition") or "").strip()
                if not expr or not level_str:
                    continue
                rank = JAPANESE_LEVEL_SCALE.parse(level_str).rank

                self._record_rank(self.expr_ranks, expr, rank, override=allow_override)
                if meaning and (allow_override or expr not in self.expr_meanings):
                    self.expr_meanings[expr] = meaning

                if reading and not has_kanji(expr):
                    self._record_rank(self.kana_only_ranks, expr, rank, override=allow_override)

                # Cross-reference JMdict entries so kanji/kana variants share the same level
                hira_reading = katakana_to_hiragana(reading) if reading else ""
                for candidate in self.jmdict.lookup_candidates(expr):
                    if hira_reading and candidate.primary_kana:
                        if candidate.primary_kana != hira_reading:
                            continue
                    self._record_rank(
                        self.entry_ranks,
                        candidate.idseq,
                        rank,
                        override=allow_override,
                    )
                    if candidate.is_usually_kana and candidate.primary_kana:
                        self._record_rank(
                            self.kana_only_ranks,
                            candidate.primary_kana,
                            rank,
                            override=allow_override,
                        )

    @staticmethod
    def _record_rank(
        mapping: dict[Any, int], key: Any, rank: int, *, override: bool
    ) -> None:
        if override or key not in mapping or rank < mapping[key]:
            mapping[key] = rank

    def classify(
        self,
        term: str,
        entry_id: int | None = None,
    ) -> tuple[str, int]:
        """Return (level_name, level_rank) for a term and optional JMdict entry ID."""
        ranks: list[int] = []
        if term in self.expr_ranks:
            ranks.append(self.expr_ranks[term])
        if entry_id is not None and entry_id in self.entry_ranks:
            ranks.append(self.entry_ranks[entry_id])
        if not has_kanji(term):
            hira = katakana_to_hiragana(term)
            if hira in self.kana_only_ranks:
                ranks.append(self.kana_only_ranks[hira])

        if ranks:
            best_rank = min(ranks)
            for lvl in JAPANESE_LEVEL_SCALE.levels:
                if lvl.rank == best_rank:
                    return lvl.name, lvl.rank

        unlisted = JAPANESE_LEVEL_SCALE.unlisted_level
        assert unlisted is not None
        return unlisted.name, unlisted.rank

    def fallback_meaning(self, term: str) -> str:
        return self.expr_meanings.get(term, "")

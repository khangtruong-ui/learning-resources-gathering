"""Fast offline JMdict dictionary store backed by jamdict-data's SQLite database."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


def katakana_to_hiragana(text: str) -> str:
    """Convert katakana characters in text to hiragana."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def has_kanji(text: str) -> bool:
    """Return True if text contains at least one CJK ideograph or iteration mark."""
    for ch in text:
        code = ord(ch)
        if (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF) or ch == "々":
            return True
    return False


def is_katakana_only(text: str) -> bool:
    """Return True if text is non-empty and consists solely of katakana / prolonged mark."""
    if not text:
        return False
    for ch in text:
        code = ord(ch)
        if not ((0x30A1 <= code <= 0x30FA) or ch == "ー"):
            return False
    return True


@dataclass(frozen=True, slots=True)
class JMdictEntry:
    """Compact in-memory representation of a JMdict entry."""

    idseq: int
    primary_kanji: str
    primary_kana: str
    glosses: tuple[str, ...]
    is_usually_kana: bool
    is_expression: bool
    is_archaic_or_obscure: bool
    has_priority: bool

    def format_glosses(self, max_glosses: int = 5) -> str:
        """Return a clean single-line English definition string."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for g in self.glosses:
            g_norm = " ".join(g.split())
            if not g_norm:
                continue
            low = g_norm.lower()
            if low in seen:
                continue
            seen.add(low)
            cleaned.append(g_norm)
            if len(cleaned) >= max_glosses:
                break
        return "; ".join(cleaned)


class JMdictStore:
    """In-memory index over JMdict from jamdict-data for microsecond lookups."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            import jamdict_data

            db_path = jamdict_data.JAMDICT_DB_PATH
        self.db_path = Path(db_path)
        self.entries: dict[int, JMdictEntry] = {}
        self.kanji_map: dict[str, list[int]] = {}
        self.kana_map: dict[str, list[int]] = {}
        self.phrase_set: set[str] = set()
        self.person_name_forms: set[str] = set()
        self._load()

    def _load(self) -> None:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            kanji_forms: dict[int, list[str]] = {}
            priority_ids: set[int] = set()

            for idseq, text, has_pri in conn.execute(
                """
                SELECT k.idseq, k.text,
                       EXISTS(SELECT 1 FROM KJP p WHERE p.kid = k.ID) AS has_pri
                FROM Kanji k
                ORDER BY k.ID
                """
            ):
                kanji_forms.setdefault(idseq, []).append(text)
                if has_pri:
                    priority_ids.add(idseq)
                self.kanji_map.setdefault(text, []).append(idseq)
                if 2 <= len(text) <= 16:
                    self.phrase_set.add(text)

            kana_forms: dict[int, list[str]] = {}
            for idseq, text, has_pri in conn.execute(
                """
                SELECT kn.idseq, kn.text,
                       EXISTS(SELECT 1 FROM KNP p WHERE p.kid = kn.ID) AS has_pri
                FROM Kana kn
                ORDER BY kn.ID
                """
            ):
                kana_forms.setdefault(idseq, []).append(text)
                if has_pri:
                    priority_ids.add(idseq)
                self.kana_map.setdefault(text, []).append(idseq)
                if 2 <= len(text) <= 16:
                    self.phrase_set.add(text)

            sense_glosses: dict[int, list[str]] = {}
            for idseq, gloss_text in conn.execute(
                """
                SELECT s.idseq, sg.text
                FROM Sense s
                JOIN SenseGloss sg ON sg.sid = s.ID
                WHERE sg.lang = 'eng'
                ORDER BY s.ID
                """
            ):
                lst = sense_glosses.setdefault(idseq, [])
                if len(lst) < 6:
                    lst.append(gloss_text)

            expr_ids: set[int] = set()
            for (idseq,) in conn.execute(
                """
                SELECT DISTINCT s.idseq
                FROM Sense s
                JOIN pos p ON p.sid = s.ID
                WHERE p.text LIKE 'expressions%'
                """
            ):
                expr_ids.add(idseq)

            uk_ids: set[int] = set()
            archaic_ids: set[int] = set()
            for idseq, misc_text in conn.execute(
                """
                SELECT s.idseq, m.text
                FROM Sense s
                JOIN misc m ON m.sid = s.ID
                """
            ):
                if misc_text == "word usually written using kana alone":
                    uk_ids.add(idseq)
                elif misc_text in {"idiomatic expression", "proverb", "yojijukugo"}:
                    expr_ids.add(idseq)
                elif misc_text in {"archaism", "obsolete term", "obscure term"}:
                    archaic_ids.add(idseq)

            for idseq, glosses in sense_glosses.items():
                kjs = kanji_forms.get(idseq)
                kns = kana_forms.get(idseq)
                if not kns and not kjs:
                    continue
                self.entries[idseq] = JMdictEntry(
                    idseq=idseq,
                    primary_kanji=kjs[0] if kjs else "",
                    primary_kana=kns[0] if kns else "",
                    glosses=tuple(glosses),
                    is_usually_kana=(idseq in uk_ids),
                    is_expression=(idseq in expr_ids),
                    is_archaic_or_obscure=(idseq in archaic_ids),
                    has_priority=(idseq in priority_ids),
                )

            # Load JMnedict person/surname/given/character name forms for optional name filtering
            for (name_text,) in conn.execute(
                """
                SELECT DISTINCT nk.text
                FROM NEKanji nk
                JOIN NETranslation tr ON tr.idseq = nk.idseq
                JOIN NETransType nt ON nt.tid = tr.ID
                WHERE nt.text IN ('surname', 'given', 'fem', 'masc', 'person', 'character')
                """
            ):
                if name_text:
                    self.person_name_forms.add(name_text)

            for name_text, ntype in conn.execute(
                """
                SELECT DISTINCT nkn.text, nt.text
                FROM NEKana nkn
                JOIN NETranslation tr ON tr.idseq = nkn.idseq
                JOIN NETransType nt ON nt.tid = tr.ID
                WHERE nt.text IN ('surname', 'given', 'fem', 'masc', 'person', 'character', 'unclass')
                """
            ):
                if not name_text:
                    continue
                if ntype == "unclass" and not is_katakana_only(name_text):
                    continue
                self.person_name_forms.add(name_text)
        finally:
            conn.close()

    def is_person_name_form(self, term: str) -> bool:
        """Return True if term appears in JMnedict as a person/surname/given/character name."""
        return term in self.person_name_forms

    def lookup_candidates(self, term: str) -> list[JMdictEntry]:
        """Return all matching JMdictEntry objects for a kanji or kana surface form."""
        ids: list[int] = []
        if has_kanji(term):
            ids = self.kanji_map.get(term, [])
        else:
            ids = self.kana_map.get(term, [])
            if not ids:
                ids = self.kanji_map.get(term, [])
        return [self.entries[i] for i in ids if i in self.entries]

    def lookup(self, term: str, reading: str = "") -> JMdictEntry | None:
        """Return the best matching JMdictEntry for term and optional reading."""
        candidates = self.lookup_candidates(term)
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]

        hira_reading = katakana_to_hiragana(reading) if reading else ""
        hira_term = katakana_to_hiragana(term)
        term_is_kana = not has_kanji(term)

        def _score(entry: JMdictEntry) -> tuple[int, int, int, int, int, int]:
            reading_match = 1 if (hira_reading and entry.primary_kana == hira_reading) else 0
            exact_primary_kana = 1 if (term_is_kana and entry.primary_kana == hira_term) else 0
            uk_match = 1 if (term_is_kana and entry.is_usually_kana) else 0
            pri_match = 1 if entry.has_priority else 0
            not_archaic = 0 if entry.is_archaic_or_obscure else 1
            return (reading_match, exact_primary_kana, uk_match, pri_match, not_archaic, -entry.idseq)

        return max(candidates, key=_score)

"""Japanese morphological word, compound, and phrase extractor powered by SudachiPy + JMdict."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import TYPE_CHECKING

from vocab_gatherer.core.models import ExtractedTerm, TermType
from vocab_gatherer.languages.base import normalize_nfkc
from vocab_gatherer.languages.japanese.dictionary import JMdictStore, katakana_to_hiragana

if TYPE_CHECKING:
    from sudachipy import Tokenizer

SENTENCE_SPLIT_RE = re.compile(r"[\n。！？!?]+")
JAPANESE_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u3400-\u4DBF々]")
INVALID_CHAR_RE = re.compile(r"[0-9A-Za-z\s「」『』（）\(\)\[\]【】、。・.,:;!?！？…―─〜～\"'`]+")

EXCLUDED_POS0 = {
    "補助記号",
    "記号",
    "空白",
    "助詞",
    "助動詞",
    "接頭辞",
    "接尾辞",
    "感動詞",
    "代名詞",
}
EXCLUDED_POS1 = {"固有名詞", "数詞", "非自立可能"}
PHRASE_EDGE_EXCLUDED_POS0 = {"補助記号", "記号", "空白"}
PHRASE_START_EXCLUDED_POS0 = {"補助記号", "記号", "空白", "助詞", "助動詞", "連体詞", "代名詞"}
PHRASE_END_EXCLUDED_POS0 = {"補助記号", "記号", "空白", "助詞"}
ALLOWED_ENDING_AUX = {"ない", "ぬ", "ず", "たい"}
LEXICAL_CONTENT_POS0 = {"名詞", "動詞", "形容詞", "形状詞", "副詞"}

TERM_PRIORITY: dict[TermType, int] = {"word": 1, "compound": 2, "phrase": 3}
MAX_CHUNK_CHARS = 8000


def _is_valid_jp_token(surface: str, lemma: str) -> bool:
    if not lemma or len(lemma) > 24:
        return False
    if not JAPANESE_CHAR_RE.search(lemma):
        return False
    # Reject tokens containing ASCII, whitespace, or punctuation
    if INVALID_CHAR_RE.search(lemma):
        return False
    # Reject single-character kana tokens (e.g., あ, ん, っ, ヶ)
    if len(lemma) == 1 and ("\u3040" <= lemma <= "\u30FF"):
        return False
    # Reject single-character katakana/hiragana surface artifacts
    if len(surface) == 1 and ("\u3040" <= surface <= "\u30FF"):
        return False
    return True


def _iter_sentence_chunks(text: str) -> list[str]:
    """Split text into sentences well within SudachiPy's ~49KB byte limit."""
    chunks: list[str] = []
    for raw_sent in SENTENCE_SPLIT_RE.split(text):
        sent = normalize_nfkc(raw_sent).strip()
        if not sent:
            continue
        if len(sent) <= MAX_CHUNK_CHARS:
            chunks.append(sent)
        else:
            for idx in range(0, len(sent), MAX_CHUNK_CHARS):
                chunks.append(sent[idx : idx + MAX_CHUNK_CHARS])
    return chunks


class JapaneseExtractor:
    """Extracts words, compounds (Mode C), and multi-word idioms/phrases from Japanese text."""

    def __init__(self, jmdict: JMdictStore) -> None:
        self.jmdict = jmdict
        self._tokenizer: Tokenizer | None = None

    @property
    def tokenizer(self) -> Tokenizer:
        if self._tokenizer is None:
            from sudachipy import Dictionary

            self._tokenizer = Dictionary().tokenizer()
        return self._tokenizer

    def _resolve_lemma(self, m: object) -> tuple[str, str]:
        """Choose canonical dictionary form that resolves in JMdict, falling back to normalized."""
        dict_form = m.dictionary_form()
        norm_form = m.normalized_form()
        reading = katakana_to_hiragana(m.reading_form())
        if self.jmdict.lookup(dict_form, reading) is not None:
            return dict_form, reading
        if norm_form != dict_form and self.jmdict.lookup(norm_form, reading) is not None:
            return norm_form, reading
        return dict_form, reading

    def extract(self, text: str) -> list[ExtractedTerm]:
        from sudachipy import SplitMode

        counts: dict[str, int] = defaultdict(int)
        meta: dict[str, tuple[str, TermType, str, str]] = {}

        def _record(
            term: str,
            reading: str,
            term_type: TermType,
            pos: str,
            sentence: str,
        ) -> None:
            counts[term] += 1
            prev = meta.get(term)
            if prev is None or TERM_PRIORITY[term_type] > TERM_PRIORITY[prev[1]]:
                snippet = sentence[:120]
                meta[term] = (reading, term_type, pos, snippet)

        for sentence in _iter_sentence_chunks(text):
            tokens_b = list(self.tokenizer.tokenize(sentence, SplitMode.B))
            tokens_c = list(self.tokenizer.tokenize(sentence, SplitMode.C))

            b_spans = {(m.begin(), m.end()) for m in tokens_b}
            emitted_spans: set[tuple[int, int]] = set()

            # Pass 1a: Long-unit compounds (Mode C spans covering >= 2 Mode B morphemes)
            for mc in tokens_c:
                span = (mc.begin(), mc.end())
                if span in b_spans:
                    continue
                pos = mc.part_of_speech()
                if pos[0] in EXCLUDED_POS0 or pos[1] in EXCLUDED_POS1:
                    continue
                lemma, reading = self._resolve_lemma(mc)
                if not _is_valid_jp_token(mc.surface(), lemma):
                    continue
                if self.jmdict.lookup(lemma, reading) is not None:
                    _record(lemma, reading, "compound", pos[0], sentence)
                    emitted_spans.add(span)

            # Pass 1b: Standard words (Mode B)
            for mb in tokens_b:
                pos = mb.part_of_speech()
                if pos[0] in EXCLUDED_POS0 or pos[1] in EXCLUDED_POS1:
                    continue
                lemma, reading = self._resolve_lemma(mb)
                if not _is_valid_jp_token(mb.surface(), lemma):
                    continue
                if self.jmdict.lookup(lemma, reading) is not None:
                    _record(lemma, reading, "word", pos[0], sentence)

            # Pass 2: Multi-word phrases & idioms (longest-first sliding window 5..2)
            n = len(tokens_b)
            matched_phrase_end = -1
            for i in range(n):
                if i < matched_phrase_end:
                    continue
                first_pos = tokens_b[i].part_of_speech()
                if first_pos[0] in PHRASE_START_EXCLUDED_POS0 or first_pos[1] == "非自立可能":
                    continue
                for length in range(min(5, n - i), 1, -1):
                    j = i + length
                    win = tokens_b[i:j]
                    last_pos = win[-1].part_of_speech()
                    if last_pos[0] in PHRASE_END_EXCLUDED_POS0:
                        continue
                    if last_pos[0] == "助動詞" and win[-1].dictionary_form() not in ALLOWED_ENDING_AUX:
                        continue
                    # Reject windows with internal punctuation/spaces
                    if any(t.part_of_speech()[0] in PHRASE_EDGE_EXCLUDED_POS0 for t in win):
                        continue
                    # Require at least one lexical content word (not auxiliary/suru-only glue)
                    if not any(
                        t.part_of_speech()[0] in LEXICAL_CONTENT_POS0
                        and t.part_of_speech()[1] != "非自立可能"
                        and t.dictionary_form() != "する"
                        for t in win
                    ):
                        continue

                    span = (win[0].begin(), win[-1].end())
                    if span in emitted_spans:
                        continue

                    # Candidate 1: conjugate-normalized tail (e.g. 拍車をかけた -> 拍車をかける)
                    cand_lemma = "".join(t.surface() for t in win[:-1]) + win[-1].dictionary_form()
                    cand_surface = "".join(t.surface() for t in win)

                    matched_phrase: str | None = None
                    matched_entry = None
                    for cand in (cand_lemma, cand_surface):
                        if cand in self.jmdict.phrase_set:
                            entry = self.jmdict.lookup(cand)
                            if entry is not None:
                                matched_phrase = cand
                                matched_entry = entry
                                break

                    if matched_phrase is None or matched_entry is None:
                        continue

                    # Keep genuine JMdict expressions/idioms, or >=3-token lexicalized phrases
                    # not starting with a bare particle unless tagged as an expression
                    if not matched_entry.is_expression:
                        if length == 2 or first_pos[0] in {"助詞", "助動詞"}:
                            continue

                    phrase_reading = katakana_to_hiragana(
                        "".join(t.reading_form() for t in win)
                    )
                    if matched_entry.primary_kana:
                        phrase_reading = matched_entry.primary_kana
                    _record(
                        matched_phrase,
                        phrase_reading,
                        "phrase",
                        "表現",
                        sentence,
                    )
                    matched_phrase_end = j
                    break

        return [
            ExtractedTerm(
                term=term,
                reading=meta[term][0],
                term_type=meta[term][1],
                pos=meta[term][2],
                frequency=freq,
                sample_sentence=meta[term][3],
            )
            for term, freq in counts.items()
        ]

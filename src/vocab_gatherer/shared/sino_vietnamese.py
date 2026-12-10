"""Offline Sino-Vietnamese (Han-Viet) character and word reading lookup."""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

DEFAULT_CHAR_TSV = Path(__file__).resolve().parent / "data" / "sino_vietnamese.tsv"
DEFAULT_PINYIN_TSV = (
    Path(__file__).resolve().parent / "data" / "sino_vietnamese_pinyin.tsv"
)

TONE_MAP: dict[str, tuple[str, int]] = {
    "ā": ("a", 1),
    "á": ("a", 2),
    "ǎ": ("a", 3),
    "à": ("a", 4),
    "ē": ("e", 1),
    "é": ("e", 2),
    "ě": ("e", 3),
    "è": ("e", 4),
    "ī": ("i", 1),
    "í": ("i", 2),
    "ǐ": ("i", 3),
    "ì": ("i", 4),
    "ō": ("o", 1),
    "ó": ("o", 2),
    "ǒ": ("o", 3),
    "ò": ("o", 4),
    "ū": ("u", 1),
    "ú": ("u", 2),
    "ǔ": ("u", 3),
    "ù": ("u", 4),
    "ǖ": ("v", 1),
    "ǘ": ("v", 2),
    "ǚ": ("v", 3),
    "ǜ": ("v", 4),
    "ü": ("v", 5),
}

# All standard Mandarin pinyin base syllables (tone-stripped; u-umlaut written as v where needed)
VALID_PINYIN_BASES: set[str] = {
    "a", "ai", "an", "ang", "ao",
    "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao", "bie", "bin", "bing", "bo", "bu",
    "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong", "cou", "cu", "cuan", "cui", "cun", "cuo",
    "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan", "dui", "dun", "duo",
    "e", "ei", "en", "eng", "er",
    "fa", "fan", "fang", "fei", "fen", "feng", "fo", "fou", "fu",
    "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
    "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
    "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun",
    "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
    "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu", "lo", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve", "lü", "lüe",
    "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu",
    "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nuo", "nv", "nve", "nü", "nüe",
    "o", "ou",
    "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu",
    "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun",
    "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "ruan", "rui", "run", "ruo",
    "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si", "song", "sou", "su", "suan", "sui", "sun", "suo",
    "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo",
    "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
    "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
    "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
    "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
}

PAREN_GROUP_RE = re.compile(r"\(([^)]+)\)")
TONE_CHAR_RE = re.compile(r"[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]")
WORD_SPLIT_RE = re.compile(r"[\s\-/'’,.;:!?()（）]+")


def is_cjk_ideograph(ch: str) -> bool:
    """Return True if ch is a CJK Unified Ideograph."""
    code = ord(ch)
    return (
        (0x4E00 <= code <= 0x9FFF)
        or (0x3400 <= code <= 0x4DBF)
        or (0xF900 <= code <= 0xFAFF)
    )


def tone_marked_to_numbered_pinyin(token: str) -> str:
    """Convert a tone-marked pinyin syllable (e.g. 'xíng', 'hào') to numbered form ('xing2', 'hao4')."""
    cleaned = token.strip().lower()
    if not cleaned:
        return ""
    if cleaned[-1] in "12345" and cleaned[:-1].isalpha():
        return cleaned

    tone = 5
    base_chars: list[str] = []
    for ch in cleaned:
        if ch in TONE_MAP:
            ascii_ch, found_tone = TONE_MAP[ch]
            base_chars.append(ascii_ch)
            if found_tone != 5:
                tone = found_tone
        elif "a" <= ch <= "z":
            base_chars.append(ch)
    base = "".join(base_chars)
    if not base:
        return ""
    return f"{base}{tone}"


def _segment_joined_pinyin(raw_token: str) -> list[str] | None:
    """Segment a joined pinyin token (e.g. 'bǎifēnzhī', 'āyí') into individual syllables."""
    raw = raw_token.strip().lower()
    if not raw:
        return []
    plain_chars = [TONE_MAP[c][0] if c in TONE_MAP else c for c in raw]
    if any(not ("a" <= c <= "z") for c in plain_chars):
        return None
    plain = "".join(plain_chars)

    n = len(plain)
    dp: list[list[tuple[int, int]] | None] = [None] * (n + 1)
    dp[0] = []
    # Prefer fewer syllables (greedy-longest preference via reverse length scan)
    for i in range(n):
        if dp[i] is None:
            continue
        for end in range(min(n, i + 6), i, -1):
            sub = plain[i:end]
            if sub in VALID_PINYIN_BASES:
                cand = dp[i] + [(i, end)]
                if dp[end] is None or len(cand) < len(dp[end]):  # type: ignore[arg-type]
                    dp[end] = cand
    if dp[n] is None:
        return None
    return [raw[s:e] for s, e in dp[n]]  # type: ignore[misc]


def extract_pinyin_syllables(text: str, count: int) -> list[str]:
    """Extract numbered pinyin syllables matching `count` Hanzi characters from a definition."""
    if count <= 0 or not text:
        return []

    candidates: list[str] = []
    for m in PAREN_GROUP_RE.finditer(text):
        inner = m.group(1).strip()
        if TONE_CHAR_RE.search(inner):
            candidates.append(inner)

    head = text.split(" - ", 1)[0].split("(", 1)[0].strip()
    if head:
        candidates.append(head)

    for cand in candidates:
        tokens = [t for t in WORD_SPLIT_RE.split(cand) if t]
        # Take leading tokens that look like pinyin (stop at English words without tones if unneeded)
        syllables: list[str] = []
        for tok in tokens:
            has_tone = bool(TONE_CHAR_RE.search(tok))
            seg = _segment_joined_pinyin(tok)
            if seg is None:
                if syllables:
                    break
                continue
            # Stop if we hit a plain ASCII non-tone word after already collecting syllables
            if not has_tone and len(syllables) >= count:
                break
            if not has_tone and tok.lower() in {"to", "n", "v", "adj", "adv", "a", "an", "the", "of"}:
                break
            syllables.extend(seg)
            if len(syllables) == count:
                break

        if len(syllables) == count:
            return [tone_marked_to_numbered_pinyin(s) for s in syllables]

    return []


class SinoVietnameseLookup:
    """Offline Hán-Việt lookup supporting Japanese Kanji and Simplified/Traditional Hanzi."""

    def __init__(
        self,
        char_tsv: Path | None = None,
        pinyin_tsv: Path | None = None,
    ) -> None:
        self.char_map: dict[str, str] = {}
        self.pinyin_map: dict[tuple[str, str], str] = {}
        self._load(char_tsv or DEFAULT_CHAR_TSV, pinyin_tsv or DEFAULT_PINYIN_TSV)

    def _load(self, char_tsv: Path, pinyin_tsv: Path) -> None:
        with char_tsv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                ch = (row.get("char") or "").strip()
                reading = (row.get("reading") or "").strip()
                if ch and reading:
                    self.char_map[ch] = reading

        if pinyin_tsv.exists():
            with pinyin_tsv.open("r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                for row in reader:
                    ch = (row.get("char") or "").strip()
                    py = (row.get("pinyin") or "").strip().lower()
                    reading = (row.get("reading") or "").strip()
                    if ch and py and reading:
                        self.pinyin_map[(ch, py)] = reading

    def lookup_char(self, ch: str, pinyin: str | None = None) -> str | None:
        if pinyin:
            hit = self.pinyin_map.get((ch, pinyin.lower()))
            if hit:
                return hit
            # Handle neutral tone fallback against toned entries if needed
            if pinyin.endswith("5"):
                base = pinyin[:-1]
                for tone in ("1", "2", "3", "4"):
                    hit = self.pinyin_map.get((ch, f"{base}{tone}"))
                    if hit:
                        return hit
            wildcard = self.pinyin_map.get((ch, "*"))
            if wildcard:
                return wildcard
        return self.char_map.get(ch)

    def lookup_word(
        self,
        word: str,
        pinyin_hint: str = "",
        *,
        uppercase: bool = True,
    ) -> str:
        """Return space-joined Sino-Vietnamese readings for all CJK ideographs in `word`."""
        ideographs = [ch for ch in word if is_cjk_ideograph(ch)]
        if not ideographs:
            return ""

        syllables = (
            extract_pinyin_syllables(pinyin_hint, len(ideographs))
            if pinyin_hint
            else []
        )

        readings: list[str] = []
        last_reading: str | None = None
        ideo_idx = 0

        for ch in word:
            if ch == "々":
                if last_reading:
                    readings.append(last_reading)
                continue
            if not is_cjk_ideograph(ch):
                continue
            py = syllables[ideo_idx] if ideo_idx < len(syllables) else None
            ideo_idx += 1
            hit = self.lookup_char(ch, pinyin=py)
            if hit:
                readings.append(hit)
                last_reading = hit
            else:
                last_reading = None

        if not readings:
            return ""
        joined = " ".join(readings)
        return joined.upper() if uppercase else joined


@lru_cache(maxsize=1)
def get_sino_vietnamese_lookup() -> SinoVietnameseLookup:
    """Return the process-wide cached SinoVietnameseLookup instance."""
    return SinoVietnameseLookup()

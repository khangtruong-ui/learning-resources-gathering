"""Modified Hepburn Kana-to-Romaji converter with no external dependencies."""

from __future__ import annotations

from vocab_gatherer.languages.japanese.dictionary import katakana_to_hiragana

DIGRAPH_MAP: dict[str, str] = {
    # Basic yoon
    "きゃ": "kya",
    "きゅ": "kyu",
    "きょ": "kyo",
    "しゃ": "sha",
    "しゅ": "shu",
    "しょ": "sho",
    "ちゃ": "cha",
    "ちゅ": "chu",
    "ちょ": "cho",
    "にゃ": "nya",
    "にゅ": "nyu",
    "にょ": "nyo",
    "ひゃ": "hya",
    "ひゅ": "hyu",
    "ひょ": "hyo",
    "みゃ": "mya",
    "みゅ": "myu",
    "みょ": "myo",
    "りゃ": "rya",
    "りゅ": "ryu",
    "りょ": "ryo",
    "ぎゃ": "gya",
    "ぎゅ": "gyu",
    "ぎょ": "gyo",
    "じゃ": "ja",
    "じゅ": "ju",
    "じょ": "jo",
    "ぢゃ": "ja",
    "ぢゅ": "ju",
    "ぢょ": "jo",
    "びゃ": "bya",
    "びゅ": "byu",
    "びょ": "byo",
    "ぴゃ": "pya",
    "ぴゅ": "pyu",
    "ぴょ": "pyo",
    # Extended loanword digraphs (katakana normalized to hiragana)
    "ふぁ": "fa",
    "ふぃ": "fi",
    "ふぇ": "fe",
    "ふぉ": "fo",
    "ふゅ": "fyu",
    "てぃ": "ti",
    "てゅ": "tyu",
    "とぅ": "tu",
    "でぃ": "di",
    "でゅ": "dyu",
    "どぅ": "du",
    "うぃ": "wi",
    "うぇ": "we",
    "うぉ": "wo",
    "ゔぁ": "va",
    "ゔぃ": "vi",
    "ゔぇ": "ve",
    "ゔぉ": "vo",
    "ゔゅ": "vyu",
    "ちぇ": "che",
    "しぇ": "she",
    "じぇ": "je",
    "つぁ": "tsa",
    "つぃ": "tsi",
    "つぇ": "tse",
    "つぉ": "tso",
    "いぇ": "ye",
    "くぁ": "kwa",
    "くぃ": "kwi",
    "くぇ": "kwe",
    "くぉ": "kwo",
    "ぐぁ": "gwa",
}

MONOGRAPH_MAP: dict[str, str] = {
    "あ": "a",
    "い": "i",
    "う": "u",
    "え": "e",
    "お": "o",
    "か": "ka",
    "き": "ki",
    "く": "ku",
    "け": "ke",
    "こ": "ko",
    "さ": "sa",
    "し": "shi",
    "す": "su",
    "せ": "se",
    "そ": "so",
    "た": "ta",
    "ち": "chi",
    "つ": "tsu",
    "て": "te",
    "と": "to",
    "な": "na",
    "に": "ni",
    "ぬ": "nu",
    "ね": "ne",
    "の": "no",
    "は": "ha",
    "ひ": "hi",
    "ふ": "fu",
    "へ": "he",
    "ほ": "ho",
    "ま": "ma",
    "み": "mi",
    "む": "mu",
    "め": "me",
    "も": "mo",
    "や": "ya",
    "ゆ": "yu",
    "よ": "yo",
    "ら": "ra",
    "り": "ri",
    "る": "ru",
    "れ": "re",
    "ろ": "ro",
    "わ": "wa",
    "ゐ": "wi",
    "ゑ": "we",
    "を": "o",
    "が": "ga",
    "ぎ": "gi",
    "ぐ": "gu",
    "げ": "ge",
    "ご": "go",
    "ざ": "za",
    "じ": "ji",
    "ず": "zu",
    "ぜ": "ze",
    "ぞ": "zo",
    "だ": "da",
    "ぢ": "ji",
    "づ": "zu",
    "で": "de",
    "ど": "do",
    "ば": "ba",
    "び": "bi",
    "ぶ": "bu",
    "べ": "be",
    "ぼ": "bo",
    "ぱ": "pa",
    "ぴ": "pi",
    "ぷ": "pu",
    "ぺ": "pe",
    "ぽ": "po",
    "ゔ": "vu",
    "ぁ": "a",
    "ぃ": "i",
    "ぅ": "u",
    "ぇ": "e",
    "ぉ": "o",
    "ゃ": "ya",
    "ゅ": "yu",
    "ょ": "yo",
    "ゎ": "wa",
}

VOWELS = set("aeiou")


def _next_syllable(hira: str, idx: int) -> tuple[str, int]:
    """Return (romaji_token, consumed_chars) starting at idx, without sokuon/n handling."""
    if idx + 1 < len(hira):
        pair = hira[idx : idx + 2]
        if pair in DIGRAPH_MAP:
            return DIGRAPH_MAP[pair], 2
    ch = hira[idx]
    if ch in MONOGRAPH_MAP:
        return MONOGRAPH_MAP[ch], 1
    return ch, 1


def kana_to_romaji(text: str) -> str:
    """Convert Japanese hiragana/katakana text into Modified Hepburn romaji."""
    if not text:
        return ""
    hira = katakana_to_hiragana(text)
    out: list[str] = []
    i = 0
    n = len(hira)

    while i < n:
        ch = hira[i]

        if ch == "ー":
            if out and out[-1] and out[-1][-1] in VOWELS:
                out.append(out[-1][-1])
            i += 1
            continue

        if ch == "っ":
            if i + 1 < n:
                nxt, _ = _next_syllable(hira, i + 1)
                if nxt.startswith("ch"):
                    out.append("t")
                elif nxt and nxt[0].isalpha() and nxt[0] not in VOWELS:
                    out.append(nxt[0])
            i += 1
            continue

        if ch == "ん":
            if i + 1 < n:
                nxt, _ = _next_syllable(hira, i + 1)
                if nxt and (nxt[0] in VOWELS or nxt[0] == "y"):
                    out.append("n'")
                else:
                    out.append("n")
            else:
                out.append("n")
            i += 1
            continue

        if ch == "・":
            out.append(" ")
            i += 1
            continue

        roma, step = _next_syllable(hira, i)
        out.append(roma)
        i += step

    return "".join(out)

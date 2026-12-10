#!/usr/bin/env python3
"""Fetch and merge MIT/Unicode Sino-Vietnamese (Han-Viet) reading tables."""

from __future__ import annotations

import ast
import csv
import io
import re
import zipfile
from pathlib import Path

import httpx

KANJIDICT_VN_BASE = "https://raw.githubusercontent.com/trungnt2910/KanjiDictVN/master/out_vn"
HANVIET_PINYIN_URL = "https://raw.githubusercontent.com/ph0ngp/hanviet-pinyin-wordlist/main/hanviet.csv"
UNIHAN_ZIP_URL = "https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip"

DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "vocab_gatherer"
    / "shared"
    / "data"
)

BRACKET_RE = re.compile(r"^\[([^\]]+)\]")

# Standard high-frequency defaults when no pinyin disambiguation is supplied
COMMON_DEFAULTS: dict[str, str] = {
    "上": "thượng",
    "下": "hạ",
    "会": "hội",
    "會": "hội",
    "合": "hợp",
    "子": "tử",
    "使": "sử",
    "万": "vạn",
    "萬": "vạn",
    "划": "hoạch",
    "劃": "hoạch",
    "台": "đài",
    "臺": "đài",
    "只": "chỉ",
    "教": "giáo",
    "説": "thuyết",
    "說": "thuyết",
    "说": "thuyết",
    "家": "gia",
    "画": "họa",
    "畫": "họa",
    "行": "hành",
    "生": "sinh",
    "時": "thời",
    "时": "thời",
    "长": "trường",
    "長": "trường",
    "重": "trọng",
    "楽": "lạc",
    "樂": "lạc",
    "乐": "lạc",
    "好": "hảo",
    "数": "số",
    "數": "số",
    "度": "độ",
    "便": "tiện",
    "着": "trước",
    "著": "trước",
    "分": "phân",
    "中": "trung",
    "大": "đại",
    "正": "chính",
    "相": "tương",
    "見": "kiến",
    "见": "kiến",
}

# Japanese kokuji that have no true Sino-Vietnamese reading
SKIP_CHARS = {"込", "働", "畑", "峠", "辻", "辿", "凪", "躾", "枠", "匂"}


def main() -> None:
    kd_all_readings: dict[str, list[str]] = {}
    kd_fallback: dict[str, str] = {}

    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for fn in ("kanji_bank_1.json", "kanji_bank_2.json"):
            resp = client.get(f"{KANJIDICT_VN_BASE}/{fn}")
            resp.raise_for_status()
            for item in resp.json():
                ch = item[0]
                if ch in SKIP_CHARS:
                    continue
                glosses = item[4] or []
                seen_r: list[str] = kd_all_readings.setdefault(ch, [])
                for g in glosses:
                    m = BRACKET_RE.match(g.strip())
                    if m:
                        reading = m.group(1).strip().split()[0].lower()
                        if reading and reading not in seen_r:
                            seen_r.append(reading)
                r1 = (item[1] or "").strip()
                if r1 and ch not in kd_fallback:
                    kd_fallback[ch] = r1.split()[0].lower()

        hv_resp = client.get(HANVIET_PINYIN_URL)
        hv_resp.raise_for_status()
        hv_char: dict[str, str] = {}
        hv_pinyin: dict[tuple[str, str], str] = {}
        for row in csv.DictReader(io.StringIO(hv_resp.text)):
            ch = (row.get("char") or "").strip()
            if not ch or ch in SKIP_CHARS:
                continue
            pinyin = (row.get("pinyin") or "").strip().lower()
            raw_vals = (row.get("hanviet") or "").strip()
            if not raw_vals:
                continue
            vals = [v.strip().lower() for v in ast.literal_eval(raw_vals) if v.strip()]
            if not vals:
                continue
            if ch not in hv_char:
                hv_char[ch] = vals[0]
            if pinyin and (ch, pinyin) not in hv_pinyin:
                hv_pinyin[(ch, pinyin)] = vals[0]

        unihan_resp = client.get(UNIHAN_ZIP_URL)
        unihan_resp.raise_for_status()
        variants: dict[str, list[str]] = {}
        unihan_vn: dict[str, str] = {}
        with zipfile.ZipFile(io.BytesIO(unihan_resp.content)) as zf:
            with zf.open("Unihan_Readings.txt") as fh:
                for line in io.TextIOWrapper(fh, encoding="utf-8"):
                    if "\tkVietnamese\t" in line:
                        cp, _, val = line.strip().split("\t")
                        unihan_vn[chr(int(cp[2:], 16))] = val.split()[0].lower()
            with zf.open("Unihan_Variants.txt") as fh:
                for line in io.TextIOWrapper(fh, encoding="utf-8"):
                    if line.startswith("#") or not line.strip():
                        continue
                    parts = line.strip().split("\t")
                    if len(parts) == 3 and parts[1] in (
                        "kTraditionalVariant",
                        "kZVariant",
                        "kSemanticVariant",
                    ):
                        src = chr(int(parts[0][2:], 16))
                        tgts = [
                            chr(int(tok.split("<")[0][2:], 16))
                            for tok in parts[2].split()
                            if tok.startswith("U+")
                        ]
                        variants.setdefault(src, []).extend(tgts)

    # Choose canonical primary reading from KanjiDictVN:
    # if Unihan kVietnamese matches one of KanjiDictVN's bracketed Han-Viet readings, prefer it;
    # otherwise take KanjiDictVN's first bracketed Han-Viet reading (avoids Unihan Nom entries).
    kd_primary: dict[str, str] = {}
    for ch, rlist in kd_all_readings.items():
        if not rlist:
            continue
        uni = unihan_vn.get(ch)
        if uni and uni in rlist:
            kd_primary[ch] = uni
        else:
            kd_primary[ch] = rlist[0]

    def _resolve_char(ch: str) -> str | None:
        if ch in SKIP_CHARS:
            return None
        if ch in COMMON_DEFAULTS:
            return COMMON_DEFAULTS[ch]
        if (ch, "*") in hv_pinyin:
            return hv_pinyin[(ch, "*")]
        for source in (kd_primary, hv_char, kd_fallback):
            if ch in source:
                return source[ch]
            for v in variants.get(ch, []):
                if v in COMMON_DEFAULTS:
                    return COMMON_DEFAULTS[v]
                if v in source:
                    return source[v]
        return None

    all_chars = (
        set(COMMON_DEFAULTS)
        | set(kd_primary)
        | set(hv_char)
        | set(kd_fallback)
        | set(variants)
    ) - SKIP_CHARS
    resolved_chars: dict[str, str] = {}
    for ch in sorted(all_chars):
        val = _resolve_char(ch)
        if val:
            resolved_chars[ch] = val

    resolved_pinyin = dict(hv_pinyin)
    for src, tgts in variants.items():
        if src in SKIP_CHARS:
            continue
        for tgt in tgts:
            for (ch, py), val in list(hv_pinyin.items()):
                if ch == tgt and (src, py) not in resolved_pinyin:
                    resolved_pinyin[(src, py)] = val

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    char_path = DATA_DIR / "sino_vietnamese.tsv"
    with char_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("char\treading\n")
        for ch, val in sorted(resolved_chars.items()):
            fh.write(f"{ch}\t{val}\n")

    pinyin_path = DATA_DIR / "sino_vietnamese_pinyin.tsv"
    with pinyin_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("char\tpinyin\treading\n")
        for (ch, py), val in sorted(resolved_pinyin.items()):
            fh.write(f"{ch}\t{py}\t{val}\n")

    print(
        f"Wrote {len(resolved_chars)} char entries to {char_path} and "
        f"{len(resolved_pinyin)} pinyin-disambiguated entries to {pinyin_path}"
    )


if __name__ == "__main__":
    main()

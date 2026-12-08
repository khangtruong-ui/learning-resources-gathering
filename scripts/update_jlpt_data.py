#!/usr/bin/env python3
"""Fetch and normalize MIT-licensed JLPT N5-N1 word lists into jlpt_vocab.tsv."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import httpx

BASE_URL = "https://raw.githubusercontent.com/jamsinclair/open-anki-jlpt-decks/main/src"
LEVELS = [
    ("n5", "N5", 1),
    ("n4", "N4", 2),
    ("n3", "N3", 3),
    ("n2", "N2", 4),
    ("n1", "N1", 5),
]
OUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "vocab_gatherer"
    / "languages"
    / "japanese"
    / "data"
    / "jlpt_vocab.tsv"
)

PAREN_RE = re.compile(r"\s*[\(（][^\)）]*[\)）]\s*")
WAVE_RE = re.compile(r"^[〜～\s]+|[〜～\s]+$")


def _has_kanji(text: str) -> bool:
    return any(0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF for ch in text)


def clean_variants(raw_expr: str) -> list[str]:
    """Split semicolon-separated expressions and strip annotations."""
    variants: list[str] = []
    for part in re.split(r"[;；]", raw_expr):
        part = part.strip()
        if not part:
            continue
        had_wave = "〜" in part or "～" in part
        no_paren = PAREN_RE.sub("", part).strip()
        cleaned = WAVE_RE.sub("", no_paren).strip()
        # Avoid turning short kana affixes like "お～" into standalone 1-char kana words,
        # while keeping N5 kanji counters/nouns like "～時" -> "時", "～回" -> "回".
        if had_wave and len(cleaned) <= 1 and not _has_kanji(cleaned):
            continue
        if cleaned:
            variants.append(cleaned)
    return variants


def clean_reading(raw_reading: str) -> str:
    part = re.split(r"[;；]", raw_reading)[0].strip()
    no_paren = PAREN_RE.sub("", part).strip()
    return WAVE_RE.sub("", no_paren).strip()


def main() -> None:
    # Keyed by (expression, reading); easiest level (lowest rank) wins.
    records: dict[tuple[str, str], tuple[int, str, str]] = {}

    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for slug, level_name, rank in LEVELS:
            resp = client.get(f"{BASE_URL}/{slug}.csv")
            resp.raise_for_status()
            reader = csv.DictReader(io.StringIO(resp.text))
            for row in reader:
                raw_expr = (row.get("expression") or "").strip()
                raw_read = (row.get("reading") or "").strip()
                meaning = " ".join((row.get("meaning") or "").split())
                if not raw_expr:
                    continue
                reading = clean_reading(raw_read)
                for expr in clean_variants(raw_expr):
                    key = (expr, reading)
                    existing = records.get(key)
                    if existing is None or rank < existing[0]:
                        records[key] = (rank, level_name, meaning)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("expression\treading\tlevel\tmeaning\n")
        for (expr, reading), (_, level_name, meaning) in sorted(
            records.items(), key=lambda kv: (kv[1][0], kv[0][0], kv[0][1])
        ):
            safe_meaning = meaning.replace("\t", " ")
            fh.write(f"{expr}\t{reading}\t{level_name}\t{safe_meaning}\n")

    print(f"Wrote {len(records)} JLPT entries to {OUT_PATH}")


if __name__ == "__main__":
    main()

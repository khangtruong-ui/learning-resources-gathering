"""Shared helpers for language processor implementations."""

from __future__ import annotations

import unicodedata


def normalize_nfkc(text: str) -> str:
    """Normalize compatibility characters (fullwidth ASCII, halfwidth kana) cleanly."""
    return unicodedata.normalize("NFKC", text)

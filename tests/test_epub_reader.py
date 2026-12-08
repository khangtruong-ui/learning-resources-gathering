"""Tests for EPUB extraction, ruby stripping, and KEPUB deduplication."""

from __future__ import annotations

import zipfile
from pathlib import Path

from vocab_gatherer.core.cache import VocabCache
from vocab_gatherer.sources.epub_reader import extract_epub_text
from vocab_gatherer.sources.local_folder import LocalFolderIngestor


def _make_sample_epub(path: Path, body_xhtml: str) -> None:
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        "<rootfiles>"
        '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    opf_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        "<manifest>"
        '<item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>'
        "</manifest>"
        "<spine><itemref idref=\"ch1\"/></spine>"
        "</package>"
    )
    xhtml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Test</title>'
        "<style>.koboSpan{}</style></head><body>"
        f"{body_xhtml}"
        "</body></html>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        zf.writestr("OEBPS/text/ch1.xhtml", xhtml)


def test_epub_ruby_stripping(tmp_path: Path) -> None:
    epub_path = tmp_path / "novel.epub"
    _make_sample_epub(
        epub_path,
        '<p><ruby>機密情報<rt>きみつじょうほう</rt></ruby>を<ruby>守<rt>まも</rt></ruby>る。</p>'
        "<p>二行目の本文です。</p>",
    )
    text = extract_epub_text(epub_path)
    lines = text.splitlines()
    assert lines == ["機密情報を守る。", "二行目の本文です。"]
    assert "きみつじょうほう" not in text
    assert "まも" not in text


def test_kepub_deduplication_and_cache_skip(tmp_path: Path) -> None:
    regular = tmp_path / "book" / "story.epub"
    kepub = tmp_path / "book" / "kepub" / "story.kepub.epub"
    _make_sample_epub(regular, "<p>最初のテスト。</p>")
    _make_sample_epub(kepub, "<p>重複のテスト。</p>")

    ingestor = LocalFolderIngestor()
    with VocabCache(tmp_path / "cache.sqlite") as cache:
        docs = list(ingestor.ingest(str(tmp_path), "ja", cache))
        assert len(docs) == 1
        assert docs[0].uri == str(regular.resolve())
        assert "最初のテスト" in docs[0].raw_text

        cache.upsert_document(docs[0])
        # Second run with unchanged mtime/size should skip cleanly
        docs_second = list(ingestor.ingest(str(tmp_path), "ja", cache))
        assert docs_second == []

"""Tests for YouTube ingestor caching, keyword/transcript merging, and block handling."""

from __future__ import annotations

from pathlib import Path

from vocab_gatherer.core.cache import VocabCache
from vocab_gatherer.sources.youtube import YouTubeIngestor


def test_youtube_ingestor_merges_description_and_transcript_and_caches(
    tmp_path: Path, monkeypatch
) -> None:
    ingestor = YouTubeIngestor()
    assert ingestor.can_handle("https://www.youtube.com/@nihongo_kiki_hajime/videos")
    assert not ingestor.can_handle(str(tmp_path))

    monkeypatch.setattr(
        ingestor,
        "_enumerate_targets",
        lambda target, max_videos: [
            ("vid12345678", "https://www.youtube.com/watch?v=vid12345678", "TestChannel")
        ],
    )
    monkeypatch.setattr(
        "vocab_gatherer.sources.youtube._fetch_transcript_via_api",
        lambda video_id, lang: ("スパイが機密情報を守る。", "asr"),
    )
    monkeypatch.setattr(
        "vocab_gatherer.sources.youtube._fetch_info_and_subtitles_via_ytdlp",
        lambda url, lang, fetch_subtitles: (
            {
                "title": "スパイの話",
                "description": "Keywords:\n機密情報（きみつじょうほう）、戦略",
                "channel": "TestChannel",
            },
            "",
        ),
    )

    with VocabCache(tmp_path / "cache.sqlite") as cache:
        docs = list(
            ingestor.ingest(
                "https://www.youtube.com/@nihongo_kiki_hajime/videos",
                "ja",
                cache,
                youtube_delay=0,
            )
        )
        assert len(docs) == 1
        assert docs[0].status == "ok"
        assert "機密情報" in docs[0].raw_text
        assert "スパイが機密情報を守る。" in docs[0].raw_text
        cache.upsert_document(docs[0])

        # Second ingest skips cached video without making network calls
        docs2 = list(
            ingestor.ingest(
                "https://www.youtube.com/@nihongo_kiki_hajime/videos",
                "ja",
                cache,
                youtube_delay=0,
            )
        )
        assert docs2 == []


def test_youtube_ingestor_records_block_without_crashing(
    tmp_path: Path, monkeypatch
) -> None:
    ingestor = YouTubeIngestor()
    monkeypatch.setattr(
        ingestor,
        "_enumerate_targets",
        lambda target, max_videos: [
            ("blk12345678", "https://www.youtube.com/watch?v=blk12345678", "TestChannel")
        ],
    )

    def _raise_block(*args, **kwargs):
        raise RuntimeError("HTTP Error 429: Too Many Requests")

    monkeypatch.setattr(
        "vocab_gatherer.sources.youtube._fetch_transcript_via_api", _raise_block
    )
    monkeypatch.setattr(
        "vocab_gatherer.sources.youtube._fetch_info_and_subtitles_via_ytdlp",
        _raise_block,
    )

    with VocabCache(tmp_path / "cache.sqlite") as cache:
        docs = list(
            ingestor.ingest(
                "https://www.youtube.com/watch?v=blk12345678",
                "ja",
                cache,
                youtube_delay=0,
            )
        )
        assert len(docs) == 1
        assert docs[0].status == "failed"
        assert "429" in (docs[0].error or "")

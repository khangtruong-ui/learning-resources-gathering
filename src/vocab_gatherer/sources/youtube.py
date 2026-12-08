"""YouTube channel/playlist/video ingestor with transcript, description, and optional OCR."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from vocab_gatherer.core.interfaces import SourceIngestor
from vocab_gatherer.core.models import SourceDocument
from vocab_gatherer.sources.text_reader import extract_subtitle_text

if TYPE_CHECKING:
    from vocab_gatherer.core.cache import VocabCache

logger = logging.getLogger(__name__)

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "music.youtube.com",
}
VIDEO_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{11}$")
URL_RE = re.compile(r"https?://\S+")


def extract_video_id(url: str) -> str | None:
    """Extract an 11-character YouTube video ID from a watch/short/youtu.be URL."""
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if host.endswith("youtu.be"):
        candidate = parsed.path.strip("/").split("/")[0]
        return candidate if VIDEO_ID_RE.match(candidate) else None
    if parsed.path == "/watch":
        v = parse_qs(parsed.query).get("v", [None])[0]
        return v if v and VIDEO_ID_RE.match(v) else None
    for prefix in ("/shorts/", "/live/", "/embed/"):
        if parsed.path.startswith(prefix):
            candidate = parsed.path[len(prefix) :].split("/")[0]
            return candidate if VIDEO_ID_RE.match(candidate) else None
    return None


def _clean_description(description: str) -> str:
    """Remove noisy URLs from video descriptions while keeping title/keyword vocabulary lines."""
    lines: list[str] = []
    for raw_line in description.splitlines():
        cleaned = URL_RE.sub("", raw_line).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def _parse_json3_subtitles(raw_json: str) -> str:
    data = json.loads(raw_json)
    lines: list[str] = []
    for event in data.get("events", []):
        segs = event.get("segs") or []
        text = "".join(seg.get("utf8", "") for seg in segs).strip()
        if text and text != "\n":
            lines.append(text.replace("\n", " "))
    return "\n".join(lines)


def _fetch_transcript_via_api(video_id: str, lang: str) -> tuple[str, str]:
    """Fetch transcript text using youtube-transcript-api, returning (text, kind)."""
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    tlist = api.list(video_id)
    lang_candidates = [lang, f"{lang}-JP" if lang == "ja" else lang]

    transcript_obj = None
    kind = "none"
    for finder, label in [
        (tlist.find_manually_created_transcript, "manual"),
        (tlist.find_generated_transcript, "asr"),
    ]:
        try:
            transcript_obj = finder(lang_candidates)
            kind = label
            break
        except Exception:
            continue

    if transcript_obj is None:
        # Fallback: check any transcript matching the language prefix
        for tr in tlist:
            if getattr(tr, "language_code", "").split("-")[0] == lang:
                transcript_obj = tr
                kind = "asr" if getattr(tr, "is_generated", False) else "manual"
                break

    if transcript_obj is None:
        return "", "none"

    fetched = transcript_obj.fetch()
    lines: list[str] = []
    for snippet in fetched:
        text = getattr(snippet, "text", None)
        if text is None and isinstance(snippet, dict):
            text = snippet.get("text", "")
        if text:
            cleaned = text.strip()
            if cleaned:
                lines.append(cleaned)
    return "\n".join(lines), kind


def _fetch_info_and_subtitles_via_ytdlp(
    video_url: str,
    lang: str,
    *,
    fetch_subtitles: bool,
) -> tuple[dict[str, Any], str]:
    """Use yt-dlp to fetch video metadata and optionally download subtitles to a temp dir."""
    import yt_dlp

    with tempfile.TemporaryDirectory() as tmpdir:
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "outtmpl": str(Path(tmpdir) / "%(id)s.%(ext)s"),
        }
        if fetch_subtitles:
            opts.update(
                {
                    "writesubtitles": True,
                    "writeautomaticsub": True,
                    "subtitleslangs": [lang, f"{lang}.*"],
                    "subtitlesformat": "vtt/srt/json3/best",
                }
            )
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(video_url, download=fetch_subtitles) or {}

        sub_text = ""
        if fetch_subtitles:
            for sub_file in sorted(Path(tmpdir).glob("*")):
                suf = sub_file.suffix.lower()
                raw = sub_file.read_text(encoding="utf-8", errors="replace")
                if suf == ".json3":
                    sub_text = _parse_json3_subtitles(raw)
                elif suf in {".vtt", ".srt"}:
                    sub_text = extract_subtitle_text(raw)
                if sub_text:
                    break

        return info, sub_text


def _ocr_video_frames(video_url: str, interval_sec: float = 4.0) -> tuple[str, str | None]:
    """Opt-in video frame OCR for burned-in on-screen scripts. Returns (ocr_text, warning)."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return "", "OCR requested but opencv-python-headless is not installed."

    ocr_fn = None
    try:
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR()

        def _run_rapid(frame_bgr: Any) -> list[str]:
            res, _ = engine(frame_bgr)
            if not res:
                return []
            return [item[1].strip() for item in res if len(item) >= 2 and item[1].strip()]

        ocr_fn = _run_rapid
    except ImportError:
        try:
            import pytesseract

            def _run_tess(frame_bgr: Any) -> list[str]:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                txt = pytesseract.image_to_string(rgb, lang="jpn+eng")
                return [ln.strip() for ln in txt.splitlines() if ln.strip()]

            ocr_fn = _run_tess
        except ImportError:
            return (
                "",
                "OCR requested but neither rapidocr-onnxruntime nor pytesseract is installed.",
            )

    import yt_dlp

    with tempfile.TemporaryDirectory() as tmpdir:
        out_tmpl = str(Path(tmpdir) / "%(id)s.%(ext)s")
        opts = {
            "quiet": True,
            "no_warnings": True,
            "format": "worst[ext=mp4]/worst",
            "outtmpl": out_tmpl,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([video_url])

        video_files = [p for p in Path(tmpdir).iterdir() if p.is_file()]
        if not video_files:
            return "", "OCR video download produced no file."

        cap = cv2.VideoCapture(str(video_files[0]))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            step = max(1, int(round(fps * interval_sec)))
            frame_idx = 0
            prev_gray = None
            collected: list[str] = []
            last_joined = ""

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % step == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if prev_gray is None or float(np.mean(cv2.absdiff(gray, prev_gray))) > 3.5:
                        prev_gray = gray
                        lines = ocr_fn(frame)
                        joined = "\n".join(lines)
                        if joined and joined != last_joined:
                            collected.extend(lines)
                            last_joined = joined
                frame_idx += 1
        finally:
            cap.release()

        return "\n".join(collected), None


class YouTubeIngestor(SourceIngestor):
    """Ingests YouTube videos, playlists, and channels cautiously with caching."""

    name = "youtube"

    def can_handle(self, target: str) -> bool:
        if not target.startswith(("http://", "https://")):
            return False
        host = urlparse(target).netloc.lower()
        return host in YOUTUBE_HOSTS or host.endswith(".youtube.com")

    def _enumerate_targets(
        self, target: str, max_videos: int
    ) -> list[tuple[str, str, str]]:
        """Return list of (video_id, video_url, channel_or_playlist_title)."""
        direct_id = extract_video_id(target)
        if direct_id:
            return [(direct_id, f"https://www.youtube.com/watch?v={direct_id}", "youtube")]

        import yt_dlp

        opts: dict[str, Any] = {
            "extract_flat": "in_playlist",
            "quiet": True,
            "no_warnings": True,
            "playlistend": max_videos,
            "ignoreerrors": True,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(target, download=False) or {}

        group_title = info.get("channel") or info.get("uploader") or info.get("title") or "youtube"
        entries = info.get("entries") or []
        videos: list[tuple[str, str, str]] = []
        for entry in entries:
            if not entry:
                continue
            vid = entry.get("id")
            if vid and VIDEO_ID_RE.match(vid):
                videos.append((vid, f"https://www.youtube.com/watch?v={vid}", group_title))
        return videos[:max_videos]

    def ingest(
        self,
        target: str,
        lang: str,
        cache: VocabCache,
        **options: Any,
    ) -> Iterator[SourceDocument]:
        max_videos: int = int(options.get("max_videos", 15))
        delay_sec: float = float(options.get("youtube_delay", 1.0))
        enable_ocr: bool = bool(options.get("youtube_ocr", False))
        ocr_interval: float = float(options.get("ocr_interval", 4.0))
        force_refetch: bool = bool(options.get("force_refetch", False))
        retry_failed: bool = bool(options.get("retry_failed", False))

        videos = self._enumerate_targets(target, max_videos=max_videos)

        fetched_any = False
        for video_id, video_url, default_group in videos:
            doc_id = f"youtube:{video_id}"
            cached = cache.get_document(doc_id)
            if cached is not None and not force_refetch:
                if cached.status == "ok":
                    continue
                if cached.status == "failed" and not retry_failed:
                    continue

            if fetched_any and delay_sec > 0:
                time.sleep(delay_sec)
            fetched_any = True

            transcript_text = ""
            transcript_kind = "none"
            errors: list[str] = []

            try:
                transcript_text, transcript_kind = _fetch_transcript_via_api(video_id, lang)
            except Exception as exc:
                errors.append(f"transcript_api: {type(exc).__name__}: {exc}")

            info: dict[str, Any] = {}
            ytdlp_sub = ""
            try:
                info, ytdlp_sub = _fetch_info_and_subtitles_via_ytdlp(
                    video_url,
                    lang,
                    fetch_subtitles=(not transcript_text),
                )
            except Exception as exc:
                errors.append(f"yt_dlp: {type(exc).__name__}: {exc}")

            if not transcript_text and ytdlp_sub:
                transcript_text = ytdlp_sub
                transcript_kind = "ytdlp_sub"

            ocr_text = ""
            ocr_warning: str | None = None
            if enable_ocr:
                try:
                    ocr_text, ocr_warning = _ocr_video_frames(video_url, interval_sec=ocr_interval)
                    if ocr_warning:
                        logger.warning("YouTube OCR (%s): %s", video_id, ocr_warning)
                except Exception as exc:
                    ocr_warning = f"{type(exc).__name__}: {exc}"
                    logger.warning("YouTube OCR failed (%s): %s", video_id, ocr_warning)

            title = (info.get("title") or "").strip()
            description = _clean_description(info.get("description") or "")
            channel = (info.get("channel") or info.get("uploader") or default_group).strip()

            sections = [s for s in (title, description, transcript_text, ocr_text) if s]
            combined_text = "\n".join(sections)

            metadata: dict[str, Any] = {
                "video_id": video_id,
                "title": title,
                "channel": channel,
                "transcript_kind": transcript_kind,
                "has_ocr": bool(ocr_text),
                "ocr_warning": ocr_warning,
                "errors": errors,
            }

            if not combined_text or (not transcript_text and not description and not ocr_text):
                yield SourceDocument(
                    doc_id=doc_id,
                    source_type="youtube",
                    source_group=channel,
                    uri=video_url,
                    lang=lang,
                    content_hash="",
                    raw_text="",
                    metadata=metadata,
                    status="failed",
                    error="; ".join(errors) or "No transcript or description available",
                )
            else:
                yield SourceDocument(
                    doc_id=doc_id,
                    source_type="youtube",
                    source_group=channel,
                    uri=video_url,
                    lang=lang,
                    content_hash=hashlib.sha256(combined_text.encode("utf-8")).hexdigest(),
                    raw_text=combined_text,
                    metadata=metadata,
                    status="ok",
                    error="; ".join(errors) if errors else None,
                )

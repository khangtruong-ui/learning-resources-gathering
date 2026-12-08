"""EPUB / KEPUB text extraction with ruby furigana stripping."""

from __future__ import annotations

import posixpath
import re
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

BLOCK_TAGS = ("p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre")
MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")


def _extract_xhtml_text(raw_bytes: bytes) -> str:
    """Parse XHTML bytes, strip furigana <rt>/<rp> and non-content tags, and extract blocks."""
    try:
        soup = BeautifulSoup(raw_bytes, "lxml")
    except Exception:
        soup = BeautifulSoup(raw_bytes, "html.parser")

    for tag in soup.find_all(["rt", "rp", "script", "style", "nav"]):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")

    root = soup.body or soup
    lines: list[str] = []

    blocks = root.find_all(BLOCK_TAGS)
    if blocks:
        for block in blocks:
            # Skip outer containers that wrap nested block elements we will visit directly
            if block.find(BLOCK_TAGS) is not None:
                continue
            raw_block = block.get_text("", strip=False)
            for subline in raw_block.splitlines():
                txt = MULTI_SPACE_RE.sub(" ", subline).strip()
                if txt:
                    lines.append(txt)
    else:
        for line in root.get_text("\n", strip=False).splitlines():
            cleaned = MULTI_SPACE_RE.sub(" ", line).strip()
            if cleaned:
                lines.append(cleaned)

    return "\n".join(lines)


def _spine_paths_from_epub(zf: zipfile.ZipFile) -> list[str]:
    """Resolve ordered XHTML content paths from container.xml + OPF spine."""
    names_set = set(zf.namelist())
    try:
        container_xml = zf.read("META-INF/container.xml")
        container_root = ET.fromstring(container_xml)
        rootfile = container_root.find(".//{*}rootfile")
        if rootfile is None:
            raise ValueError("Missing rootfile in container.xml")
        opf_path = rootfile.attrib["full-path"]
        opf_dir = posixpath.dirname(opf_path)

        opf_root = ET.fromstring(zf.read(opf_path))
        manifest: dict[str, tuple[str, str]] = {}
        for item in opf_root.findall(".//{*}manifest/{*}item"):
            item_id = item.attrib.get("id", "")
            href = urllib.parse.unquote(item.attrib.get("href", ""))
            media_type = item.attrib.get("media-type", "")
            if item_id and href:
                resolved = posixpath.normpath(posixpath.join(opf_dir, href))
                manifest[item_id] = (resolved, media_type)

        spine_paths: list[str] = []
        for itemref in opf_root.findall(".//{*}spine/{*}itemref"):
            idref = itemref.attrib.get("idref", "")
            if idref in manifest:
                path, media_type = manifest[idref]
                if path in names_set and (
                    "html" in media_type
                    or path.lower().endswith((".xhtml", ".html", ".htm"))
                ):
                    spine_paths.append(path)
        if spine_paths:
            return spine_paths
    except Exception:
        pass

    return sorted(
        n
        for n in names_set
        if n.lower().endswith((".xhtml", ".html", ".htm"))
        and not posixpath.basename(n).startswith("._")
    )


def extract_epub_text(path: Path) -> str:
    """Extract clean reading-order text from an EPUB or KEPUB file."""
    with zipfile.ZipFile(path, "r") as zf:
        content_paths = _spine_paths_from_epub(zf)
        chunks: list[str] = []
        for rel_path in content_paths:
            try:
                raw_bytes = zf.read(rel_path)
            except KeyError:
                continue
            text = _extract_xhtml_text(raw_bytes)
            if text:
                chunks.append(text)
    return "\n".join(chunks)

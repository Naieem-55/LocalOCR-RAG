"""Multilingual recursive text chunking + per-document language detection."""
from __future__ import annotations

import re
from dataclasses import dataclass

from langdetect import DetectorFactory, detect_langs

from .config import settings

DetectorFactory.seed = 0  # deterministic langdetect

# Separators tried in order; includes Bangla danda "।".
_SEPARATORS = ["\n\n", "\n", "।", ". ", "? ", "! ", "; ", ", ", " ", ""]

_BANGLA_RE = re.compile(r"[ঀ-৿]")


@dataclass
class Chunk:
    text: str
    chunk_idx: int
    page: int


def detect_language(text: str) -> str:
    """Return 'bn', 'en', or 'mixed' based on script + langdetect."""
    sample = text.strip()
    if not sample:
        return "unknown"
    bangla_chars = len(_BANGLA_RE.findall(sample))
    latin_chars = len(re.findall(r"[A-Za-z]", sample))
    total = bangla_chars + latin_chars
    if total == 0:
        return "unknown"
    bn_ratio = bangla_chars / total
    if 0.2 <= bn_ratio <= 0.8:
        return "mixed"
    if bn_ratio > 0.8:
        return "bn"
    if bn_ratio < 0.2:
        # confirm with langdetect for non-bangla -> default en
        try:
            langs = detect_langs(sample[:2000])
            top = str(langs[0]).split(":")[0]
            return "bn" if top == "bn" else "en"
        except Exception:
            return "en"
    return "mixed"


def _recursive_split(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []

    # find the best separator that actually appears
    sep = next((s for s in _SEPARATORS if s and s in text), "")
    if sep == "":
        # hard wrap by chars with overlap
        out, start = [], 0
        while start < len(text):
            out.append(text[start : start + size])
            start += size - overlap
        return [c for c in out if c.strip()]

    parts = text.split(sep)
    chunks: list[str] = []
    buf = ""
    for part in parts:
        piece = part + sep
        if len(buf) + len(piece) <= size:
            buf += piece
        else:
            if buf.strip():
                chunks.append(buf.strip())
            if len(piece) > size:
                chunks.extend(_recursive_split(piece, size, overlap))
                buf = ""
            else:
                # carry overlap tail from previous buffer
                tail = buf[-overlap:] if overlap and buf else ""
                buf = tail + piece
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def chunk_pages(pages: list[tuple[int, str]]) -> list[Chunk]:
    """pages: list of (page_number, page_text). Returns ordered chunks."""
    size = settings.chunk_size
    overlap = settings.chunk_overlap
    chunks: list[Chunk] = []
    idx = 0
    for page_no, text in pages:
        for piece in _recursive_split(text, size, overlap):
            chunks.append(Chunk(text=piece, chunk_idx=idx, page=page_no))
            idx += 1
    return chunks

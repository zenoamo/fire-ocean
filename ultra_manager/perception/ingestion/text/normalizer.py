"""NFC and whitespace cleanup that keeps paragraph boundaries.

Compatibility folding such as NFKC is not applied, because it changes
characters that can carry meaning.
"""

from __future__ import annotations

import unicodedata

from ultra_manager.perception.records import SourceDocument


def normalize(document: SourceDocument) -> SourceDocument:
    original = document.original_text or document.normalized_content
    lines = original.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned = [unicodedata.normalize("NFC", line.rstrip(" \t")) for line in lines]
    text = "\n".join(cleaned).strip("\n")
    paragraphs = [part for part in text.split("\n\n")]
    document.normalized_content = text
    document.metadata = {
        **document.metadata,
        "normalization": "NFC",
        "paragraph_count": len(paragraphs) if text else 0,
        "language_hint": _language_hint(text),
        "spans_refer_to": "normalized_content",
    }
    return document


def _language_hint(text: str) -> str:
    kana = sum(1 for char in text if "\u3040" <= char <= "\u30ff" or "\u4e00" <= char <= "\u9fff")
    latin = sum(1 for char in text if "A" <= char <= "Z" or "a" <= char <= "z")
    if kana and latin:
        return "mixed"
    if kana:
        return "ja"
    if latin:
        return "en"
    return "unknown"

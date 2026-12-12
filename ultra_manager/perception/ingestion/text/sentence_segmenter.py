"""Split sentences without breaking decimal numbers."""

from __future__ import annotations

import re

from ultra_manager.perception.records import Span


_BOUNDARY = re.compile(r"(?<=[。！？!?])\s*|(?<=[^0-9])\.(?=\s|$)")


def segment(text: str) -> list[Span]:
    spans: list[Span] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        end = match.end()
        piece = text[start:end].strip()
        if piece:
            inner_start = start + text[start:end].find(piece)
            spans.append(Span(inner_start, inner_start + len(piece), piece))
        start = end
    tail = text[start:].strip()
    if tail:
        inner_start = start + text[start:].find(tail)
        spans.append(Span(inner_start, inner_start + len(tail), tail))
    return spans

"""Opt-in connection of the prose extractor to the knowledge cycle.

The adjudication path (``web_cycle.KnowledgeCycle.learn_term``)
uses the frozen definitional extractor ``extract_triples``; that
file is under the evaluation freeze and must not change.  The
prose extractor (``prose_extract.py``) therefore stayed
unconnected: measured separately, never feeding the graph.

This module connects it *opt-in only*:

- ``extract_combined(text, topic="", prose=False)`` -- with the
  default ``prose=False`` this is exactly the frozen extractor.
  With ``prose=True`` it merges frozen + prose triples,
  deduplicated by (subject, relation, object), frozen first.
  Negated/hedged prose claims are excluded by ``extract_prose``
  itself, so they never enter as asserted facts.
- ``ProseKnowledgeCycle`` -- a ``KnowledgeCycle`` subclass whose
  ``learn_term`` runs with the combined extractor.  Everything
  else (provenance, independence clustering, two-axis
  adjudication, abstention, audit log) is the frozen machinery
  unchanged, so prose-found triples go through exactly the same
  defenses as definitional ones.  The default ``KnowledgeCycle``
  behaviour is untouched.

Implementation note: ``learn_term`` calls the module-level
``web_cycle.extract_triples``; the subclass temporarily swaps
that reference for a combined-extractor closure and restores it
in a ``finally`` block.  This is not thread-safe for concurrent
``learn_term`` calls on different cycle types in one process --
stated plainly rather than hidden.  It exists because the
frozen file cannot grow an extractor parameter until the
evaluation is explicitly unfrozen.

Honest limit: connecting the extractor does not make its
output correct.  Real-prose precision is unmeasured (see
README); the adjudication layer treats prose triples as
ordinary claims from their page source, nothing more.
"""

from __future__ import annotations

from . import web_cycle
from .graph import Triple
from .prose_extract import extract_prose
from .sources import canonical_page, safe_found_by
from .web_cycle import KnowledgeCycle, LearnReport, Page

# Captured at import time: ProseKnowledgeCycle temporarily swaps
# web_cycle.extract_triples, and extract_combined must keep calling
# the frozen original, not the swapped closure (infinite recursion).
_FROZEN_EXTRACT = web_cycle.extract_triples


def extract_combined(text: str, topic: str = "",
                     prose: bool = False,
                     prose_min_confidence: float = 0.0) -> list[Triple]:
    """Frozen extraction, optionally merged with prose extraction.

    ``prose=False`` (default) returns exactly
    ``web_cycle.extract_triples(text)``.  ``prose=True`` appends
    prose triples whose (subject, relation, object) key is not
    already present, preserving order (frozen triples first).
    """
    triples = _FROZEN_EXTRACT(text)
    if not prose:
        return triples
    seen = {(t.subject, t.relation, t.obj) for t in triples}
    for triple in extract_prose(
            text, topic=topic, min_confidence=prose_min_confidence):
        key = (triple.subject, triple.relation, triple.obj)
        if key not in seen:
            seen.add(key)
            triples.append(triple)
    return triples


class ProseKnowledgeCycle(KnowledgeCycle):
    """KnowledgeCycle that also learns from ordinary prose.

    Opt-in: constructing this class instead of ``KnowledgeCycle``
    is the explicit decision to let prose-extracted triples into
    the same provenance/adjudication machinery.  ``learn_term``
    passes the queried term as the prose extractor's topic, so
    omitted-subject sentences can attach to it.
    ``prose_min_confidence`` gates low-confidence prose triples
    out before adjudication (default 0.0 keeps all; the
    real-prose corpus suggests ~0.7 trades recall for precision).
    """

    def __init__(self, *args, prose_min_confidence: float = 0.0,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.prose_min_confidence = prose_min_confidence

    def learn_term(self, term: str,
                   found_by: str = "agent") -> LearnReport:
        original = web_cycle.extract_triples

        def combined(text: str) -> list[Triple]:
            return extract_combined(
                text, topic=term, prose=True,
                prose_min_confidence=self.prose_min_confidence)

        web_cycle.extract_triples = combined  # type: ignore[misc]
        # Same ingestion-boundary rules as Browser/bulk: scheme-
        # insensitive source identity, and web-found claims never
        # carry the human-taught contributor label.
        original_source = self.source

        def canonical_source(t: str):
            return [canonical_page(pg) if isinstance(pg, Page) else pg
                    for pg in original_source(t)]

        self.source = canonical_source
        try:
            return super().learn_term(
                term, found_by=safe_found_by(found_by))
        finally:
            web_cycle.extract_triples = original  # type: ignore[misc]
            self.source = original_source

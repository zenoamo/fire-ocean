"""Attach provenance. Text support is not confirmation."""

from __future__ import annotations

from ultra_manager.perception.records import PerceptionError, Span, Uncertainty, provenance_for


def ground(bundle: dict, *, source_id: str, source_timestamp: str | None, configuration_hash: str) -> dict:
    if not source_id:
        raise PerceptionError("grounding", "source_id is required")
    for collection in ("entities", "attributes", "relations", "temporals", "events", "hypotheses"):
        for item in bundle[collection]:
            span = item.get("source_span")
            item["provenance"] = provenance_for(
                source_id=source_id,
                span=None if span is None else Span(span["start"], span["end"], span["text"]),
                source_timestamp=source_timestamp,
                configuration_hash=configuration_hash,
            )
            item.setdefault("uncertainty", Uncertainty.UNKNOWN.value)
            if item["uncertainty"] == Uncertainty.CONFIRMED.value:
                raise PerceptionError("grounding", "rules cannot mark an extraction as CONFIRMED")
    bundle["grounding"] = {
        "confirmed_by_upl": False,
        "note": "SUPPORTED means the source states it. CONFIRMED is reserved for a separate check.",
    }
    return bundle

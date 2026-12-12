"""Confidence slots. Uncalibrated scores are not probabilities."""

from __future__ import annotations


def summarize(items: list[dict]) -> dict:
    populated = []
    for item in items:
        confidence = item.get("confidence") or {}
        if confidence.get("calibrated") is True:
            raise ValueError("this layer has no calibration fit")
        for slot in ("extraction_confidence", "grounding_confidence", "relation_confidence", "temporal_confidence"):
            value = confidence.get(slot)
            if isinstance(value, (int, float)):
                populated.append({"slot": slot, "value": value, "calibrated": False})
    return {
        "scores": populated,
        "calibrated": False,
        "note": "scores are rule strengths; no reliability diagram has been fit",
    }

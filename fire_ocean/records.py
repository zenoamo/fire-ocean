"""Versioned envelopes around records the research cycle already has.

Existing ``Triple`` and episodic-memory rows are not rewritten.
A new envelope is schema 1.  ``created_at`` is a wall clock and
is not a measurement of a hypothesis.
"""

from __future__ import annotations

from datetime import datetime, timezone

from .version import __version__


SCHEMA_VERSION = 1

RECORD_TYPES = (
    "Observation",
    "Evidence",
    "Entity",
    "Relation",
    "Hypothesis",
    "HypothesisComparison",
    "Prediction",
    "ObservationCandidate",
    "Experiment",
    "ExperimentResult",
    "ReasoningTrace",
    "MemoryRecord",
    "EvaluationResult",
)


def envelope(
    *,
    record_id: str,
    record_type: str,
    experiment_id: str,
    seed: int | None,
    dataset_id: str,
    source: str,
    state: str,
    payload: dict,
    parent_id: str | None = None,
) -> dict:
    if record_type not in RECORD_TYPES:
        raise ValueError(f"unknown record type: {record_type}")
    return {
        "schema_version": SCHEMA_VERSION,
        "record_id": record_id,
        "record_type": record_type,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "system_version": __version__,
        "source": source,
        "experiment_id": experiment_id,
        "seed": seed,
        "dataset_id": dataset_id,
        "parent_id": parent_id,
        "state": state,
        "history": [],
        "payload": payload,
    }

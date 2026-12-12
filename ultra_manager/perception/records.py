"""Shared records. Extraction output is not a confirmed fact."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from enum import Enum


SCHEMA_VERSION = "upl-1"
EXTRACTION_METHOD = "upl-rules"
EXTRACTION_VERSION = "1"


class Uncertainty(str, Enum):
    CONFIRMED = "CONFIRMED"
    SUPPORTED = "SUPPORTED"
    INFERRED = "INFERRED"
    HYPOTHESIS = "HYPOTHESIS"
    AMBIGUOUS = "AMBIGUOUS"
    UNKNOWN = "UNKNOWN"
    REFUTED = "REFUTED"


class PerceptionError(ValueError):
    def __init__(self, step: str, message: str) -> None:
        self.step = step
        super().__init__(f"{step}: {message}")


class EmptyInput(PerceptionError):
    pass


class InputTooLarge(PerceptionError):
    pass


class PerceptionTimeout(PerceptionError):
    pass


class PerceptionBudgetError(PerceptionError):
    pass


class GraphError(PerceptionError):
    pass


def stable_id(prefix: str, *parts: object) -> str:
    raw = "\n".join(str(part) for part in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def uncalibrated(value: float | None, slot: str) -> dict:
    scores = {
        "extraction_confidence": None,
        "grounding_confidence": None,
        "relation_confidence": None,
        "temporal_confidence": None,
    }
    scores[slot] = value
    return {
        **scores,
        "calibrated": False,
        "meaning": "rule match strength, not a probability",
    }


@dataclass
class Span:
    start: int
    end: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SourceDocument:
    data_id: str
    source_type: str
    source_id: str
    raw_reference: str
    normalized_content: str
    timestamp: str | None
    metadata: dict
    schema_version: str = SCHEMA_VERSION
    original_text: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def provenance_for(
    *,
    source_id: str,
    span: Span | None,
    source_timestamp: str | None,
    configuration_hash: str,
    parents: tuple[str, ...] = (),
) -> dict:
    if not source_id:
        raise PerceptionError("grounding", "source_id is required")
    return {
        "source_id": source_id,
        "source_span": None if span is None else span.to_dict(),
        "source_timestamp": source_timestamp,
        "extraction_model": EXTRACTION_METHOD,
        "extraction_version": EXTRACTION_VERSION,
        "processing_configuration": configuration_hash,
        "parent_observation_ids": list(parents),
    }


@dataclass
class Observation:
    observation_id: str
    kind: str
    payload: dict
    uncertainty: str
    provenance: dict
    confidence: dict
    polarity: str = "positive"
    note: str = "stated by the source; not an independently verified fact"

    def to_dict(self) -> dict:
        return asdict(self)

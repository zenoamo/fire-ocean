"""One perception run, including the step that failed."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PerceptionRun:
    ok: bool
    failed_step: str | None
    steps: list[dict] = field(default_factory=list)
    document: dict | None = None
    features: dict | None = None
    bundle: dict | None = None
    symbols: list[dict] = field(default_factory=list)
    graph: dict | None = None
    events: dict | None = None
    validation: dict | None = None
    concepts: list[dict] = field(default_factory=list)
    novelty: list[dict] = field(default_factory=list)
    memory_usage: dict = field(default_factory=dict)
    configuration_hash: str = ""
    error: str | None = None
    stage_seconds: dict = field(default_factory=dict)
    rss_before: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        bundle = self.bundle or {}
        return {
            "ok": self.ok,
            "failed_step": self.failed_step,
            "error": self.error,
            "steps": self.steps,
            "document": self.document,
            "features": self.features,
            "entities": bundle.get("entities", []),
            "attributes": bundle.get("attributes", []),
            "relations": bundle.get("relations", []),
            "temporals": bundle.get("temporals", []),
            "events": bundle.get("events", []),
            "hypotheses": bundle.get("hypotheses", []),
            "symbols": self.symbols,
            "graph": self.graph,
            "event_graph": self.events,
            "validation": self.validation,
            "concepts": self.concepts,
            "novelty": self.novelty,
            "memory_usage": self.memory_usage,
            "rss_before": self.rss_before,
            "rss_after": self.memory_usage,
            "stage_seconds": self.stage_seconds,
            "configuration_hash": self.configuration_hash,
        }

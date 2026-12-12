"""Run ingestion through validation. External models stay disconnected."""

from __future__ import annotations

import time

from ultra_manager.perception.grounding.confidence import summarize as summarize_confidence
from ultra_manager.perception.grounding.provenance import ground
from ultra_manager.perception.ingestion.text.loader import load_text
from ultra_manager.perception.ingestion.text.normalizer import normalize
from ultra_manager.perception.ingestion.text.sentence_segmenter import segment
from ultra_manager.perception.learning.concept_induction import ConceptLedger
from ultra_manager.perception.learning.novelty_detection import detect
from ultra_manager.perception.limits import DEFAULTS, configuration_hash
from ultra_manager.perception.pipeline.processor import build_events, build_graph
from ultra_manager.perception.pipeline.result import PerceptionRun
from ultra_manager.perception.records import PerceptionBudgetError, PerceptionError, PerceptionTimeout
from ultra_manager.perception.representation.feature_extractor import extract_features
from ultra_manager.perception.representation.symbol_extractor import symbolize
from ultra_manager.perception.representation.text_rules import extract_document
from ultra_manager.perception.structure.causal_hypothesis import CausalStore
from ultra_manager.perception.structure.structure_validator import validate

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


class PerceptionOrchestrator:
    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(DEFAULTS)
        if config:
            self.config.update(config)
        if self.config.get("external_models") is not False or self.config.get("external_network") is not False:
            raise PerceptionError("config", "external access must stay disabled")
        self.cancelled = False
        self._concepts = ConceptLedger()

    def cancel(self) -> None:
        self.cancelled = True

    def run_text(self, text: str, *, source_id: str = "inline", timestamp: str | None = None) -> PerceptionRun:
        config_hash = configuration_hash(self.config)
        run = PerceptionRun(ok=False, failed_step=None, configuration_hash=config_hash)
        run.rss_before = _memory()
        deadline = time.monotonic() + float(self.config["timeout_s"])
        started = time.perf_counter()
        step = "start"
        bundle = None
        graph_seconds = None
        try:
            self._guard(step, deadline)
            self._check_budget(text)
            step = "ingestion"
            self._guard(step, deadline)
            document = load_text(text, source_id=source_id, max_chars=int(self.config["max_chars"]), timestamp=timestamp)
            step = "normalization"
            self._guard(step, deadline)
            document = normalize(document)
            run.document = document.to_dict()
            step = "features"
            self._guard(step, deadline)
            sentences = segment(document.normalized_content)
            run.features = extract_features(document, sentences)
            step = "extraction"
            self._guard(step, deadline)
            bundle = extract_document(sentences, source_id)
            if len(bundle["entities"]) > int(self.config.get("max_entities", 10000)):
                raise PerceptionError("extraction", "entity limit reached")
            if len(bundle["relations"]) > int(self.config.get("max_relations", 10000)):
                raise PerceptionError("extraction", "relation limit reached")
            step = "grounding"
            self._guard(step, deadline)
            ground(bundle, source_id=source_id, source_timestamp=timestamp, configuration_hash=config_hash)
            bundle["confidence_summary"] = summarize_confidence(
                bundle["entities"] + bundle["attributes"] + bundle["relations"] + bundle["temporals"]
            )
            step = "symbols"
            self._guard(step, deadline)
            run.symbols = symbolize(bundle, source_id)
            step = "graph"
            self._guard(step, deadline)
            graph_started = time.perf_counter()
            graph = build_graph(bundle, max_nodes=int(self.config["max_nodes"]), max_edges=int(self.config["max_edges"]))
            graph_seconds = time.perf_counter() - graph_started
            events = build_events(bundle)
            store = CausalStore()
            for hypothesis in bundle["hypotheses"]:
                store.add(hypothesis)
            step = "validation"
            self._guard(step, deadline)
            validation = validate(graph, bundle)
            bundle["problems"] = validation["problems"]
            run.concepts = self._concepts.observe(graph, attributes=bundle.get("attributes", []))
            run.novelty = detect(bundle, known_predicates=set(), known_attributes=set())
            run.bundle = bundle
            run.graph = graph.to_dict()
            run.events = events.to_dict()
            run.validation = validation
            run.memory_usage = _memory()
            run.stage_seconds = _stages(bundle, graph_seconds, time.perf_counter() - started)
            run.ok = True
            run.steps.append({"step": step, "ok": True})
            return run
        except (PerceptionError, KeyError, ValueError) as exc:
            run.ok = False
            run.graph = None
            run.failed_step = getattr(exc, "step", step)
            run.error = str(exc)
            run.steps.append({"step": run.failed_step, "ok": False, "error": str(exc)})
            run.memory_usage = _memory()
            run.stage_seconds = _stages(bundle, graph_seconds, time.perf_counter() - started)
            return run

    def _guard(self, step: str, deadline: float) -> None:
        if self.cancelled:
            raise PerceptionError(step, "cancelled")
        if float(self.config["timeout_s"]) <= 0 or time.monotonic() > deadline:
            raise PerceptionTimeout(step, "timeout")

    def _check_budget(self, text: str) -> None:
        estimate = len(text.encode("utf-8")) * 8
        if estimate > int(self.config["memory_budget_bytes"]):
            raise PerceptionBudgetError("ingestion", f"estimated {estimate} bytes exceeds the budget")


def _stages(bundle: dict | None, graph_seconds: float | None, total_seconds: float) -> dict:
    measurements = {} if bundle is None else bundle.get("measurements") or {}

    def measured(value: float | None, note: str) -> dict:
        if value is None:
            return {"value": None, "kind": "unavailable", "unit": "seconds", "note": note}
        return {"value": value, "kind": "measured", "unit": "seconds", "note": note}

    return {
        "entity_extraction": measured(
            measurements.get("entity_extraction_s"),
            "Japanese entity and attribute patterns inside extract_document",
        ),
        "relation_extraction": measured(
            measurements.get("relation_extraction_s"),
            "relation patterns; English attribute patterns share this measured span",
        ),
        "graph_construction": measured(graph_seconds, "KnowledgeGraph construction"),
        "total_pipeline": measured(total_seconds, "ingestion through the returning step"),
    }


def _memory() -> dict:
    if psutil is None:
        return {"value": None, "kind": "unavailable", "unit": "bytes", "note": "psutil is not installed"}
    return {
        "value": int(psutil.Process().memory_info().rss),
        "kind": "measured",
        "unit": "bytes",
        "note": "process RSS sample, not an exact peak",
    }

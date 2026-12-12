"""Inputs and graphs that must fail closed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ultra_manager.perception.ingestion.image.loader import inspect_image
from ultra_manager.perception.ingestion.text.loader import load_text_file
from ultra_manager.perception.pipeline.orchestrator import PerceptionOrchestrator
from ultra_manager.perception.records import GraphError
from ultra_manager.perception.structure.knowledge_graph import KnowledgeGraph


def test_empty_huge_and_budget_failures(tmp_path):
    empty = PerceptionOrchestrator().run_text("  ", source_id="empty")
    assert empty.ok is False
    assert empty.failed_step == "ingestion"
    huge = PerceptionOrchestrator({"max_chars": 10}).run_text("あ" * 11, source_id="huge")
    assert huge.ok is False
    assert huge.failed_step == "ingestion"
    budget = PerceptionOrchestrator({"memory_budget_bytes": 16, "max_chars": 1000}).run_text("あ" * 20, source_id="budget")
    assert budget.ok is False
    timed = PerceptionOrchestrator({"timeout_s": 0}).run_text("大阪は都市である。", source_id="time")
    assert timed.ok is False
    assert timed.failed_step == "start"
    orchestrator = PerceptionOrchestrator()
    orchestrator.cancel()
    cancelled = orchestrator.run_text("大阪は都市である。", source_id="stop")
    assert cancelled.ok is False
    assert "cancelled" in cancelled.error
    path = tmp_path / "notes.txt"
    path.write_text("あ" * 50, encoding="utf-8")
    with pytest.raises(Exception):
        load_text_file(path, max_chars=10, max_bytes=1000)


def test_bad_image_bad_graph_and_unknown_endpoint(tmp_path):
    with pytest.raises(Exception):
        inspect_image(b"not an image")
    graph = KnowledgeGraph(max_nodes=1)
    graph.add_node("only", normalized_name="one", entity_type="unknown")
    with pytest.raises(GraphError):
        graph.add_node("two", normalized_name="two", entity_type="unknown")
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"format_version": 99, "nodes": [], "edges": []}), encoding="utf-8")
    with pytest.raises(GraphError):
        KnowledgeGraph.load(path)
    limited = PerceptionOrchestrator({"max_nodes": 1}).run_text("ミナは神戸に住む。", source_id="cap")
    assert limited.ok is False
    assert limited.failed_step == "graph"


def test_provenance_requires_a_source():
    from ultra_manager.perception.grounding.provenance import ground

    with pytest.raises(Exception):
        ground({"entities": [], "attributes": [], "relations": [], "temporals": [], "events": [], "hypotheses": []}, source_id="", source_timestamp=None, configuration_hash="x")

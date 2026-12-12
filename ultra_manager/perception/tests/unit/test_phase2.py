"""Phase 2 checks for grouping, held-out data, reliability, and measurement."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

import pytest

from ultra_manager.perception.cli import main
from ultra_manager.perception.evaluation.calibration import calibration_report, expected_calibration_error
from ultra_manager.perception.evaluation.datasets import datasets_in, find_leakage, load_dataset, validate_dataset
from ultra_manager.perception.evaluation.error_analysis.classify import classify_case
from ultra_manager.perception.evaluation.independent import evaluate_path
from ultra_manager.perception.evaluation.performance import measure_pipeline
from ultra_manager.perception.evaluation.statistics import summarize_samples
from ultra_manager.perception.ingestion.text.loader import load_text
from ultra_manager.perception.ingestion.text.normalizer import normalize
from ultra_manager.perception.ingestion.video.loader import load_video
from ultra_manager.perception.learning.concept_induction import ConceptLedger
from ultra_manager.perception.limits import configuration_hash, load_default
from ultra_manager.perception.pipeline.orchestrator import PerceptionOrchestrator
from ultra_manager.perception.records import EXTRACTION_METHOD
from ultra_manager.perception.structure.knowledge_graph import KnowledgeGraph, diff
from ultra_manager.perception.structure.structure_validator import validate


ROOT = Path(__file__).resolve().parents[4]
DATA = Path(__file__).resolve().parents[2] / "datasets" / "upl-generalization-eval-1"
CALIBRATION = Path(__file__).resolve().parents[2] / "datasets" / "upl-calibration-1" / "calibration.json"
FROZEN = {
    "ultra_manager/perception/tests/fixtures/eval.json": "db364a58f726a7676415974f240133fd9b2b3d348e9f1426c8bf124a4cdc366c",
    "ultra_manager/perception/tests/fixtures/dev.json": "871a1cae8cd1d72f027716d833fefbeee9810077f72ae9504fb1b1bb9e20350e",
    "docs/evaluation-freeze.md": "2672923f705dfee0e59ab64b02651700fba5f570b4bdad55457d0659758a29e6",
    "fire_ocean/reservoir.py": "ea84e935df2be142a5d20fecff3b3913b3a5d7caa446994b7189bc7a26da34df",
    "oku_lab/reports/oku-20261212T092914576789Z-75403aba8446.json": "e37e441fd3f6269da06312e9601ca4ebe9a68abd3f872de54797a86406044706",
    "oku_lab/reports/oku-20261212T092914576789Z-75403aba8446.csv": "88936bcd4b694176a2eeb4475d5c2d012e5379708392f4f27a2171ffb2dc8f8e",
}


def _attribute(subject: str, name: str, value: int, unit: str) -> dict:
    return {"subject": subject, "name": name, "value": value, "unit": unit, "polarity": "positive", "unit_valid": True}


def _graph_with(rows: dict[str, list[dict]]) -> KnowledgeGraph:
    graph = KnowledgeGraph()
    for name in rows:
        graph.add_node(name, normalized_name=name, entity_type="physical_object", source_id="group")
    return graph


def test_attribute_structure_groups_entities_and_keeps_values_separate():
    ledger = ConceptLedger()
    graph = _graph_with({"試料A": [], "試料B": []})
    attributes = [_attribute("試料A", "temperature", 18, "degree_celsius"), _attribute("試料B", "temperature", 30, "degree_celsius")]
    created = ledger.observe(graph, attributes)
    structure = [item for item in created if item["basis"] == "attribute_structure"]
    assert len(structure) == 1
    assert structure[0]["status"] == "candidate"
    assert structure[0]["values_used"] is False
    assert set(structure[0]["entity_ids"]) == {"試料A", "試料B"}
    assert structure[0]["structure"][0]["name"] == "temperature"
    assert structure[0]["structure"][0]["unit"] == "degree_celsius"
    held = ledger.promote(structure[0]["candidate_id"], human_confirmed=False, reviewer="reviewer")
    assert held["status"] == "candidate"
    same_value = ConceptLedger().observe(
        _graph_with({"試料A": [], "試料B": []}),
        [_attribute("試料A", "temperature", 18, "degree_celsius"), _attribute("試料B", "temperature", 18, "degree_celsius")],
    )
    shared = [item for item in same_value if item["basis"] == "attribute_structure"][0]
    assert shared["values_used"] is False


def test_different_names_units_and_partial_attributes_do_not_merge():
    different_names = ConceptLedger().observe(
        _graph_with({"試料A": [], "試料B": []}),
        [_attribute("試料A", "temperature", 18, "degree_celsius"), _attribute("試料B", "mass", 18, "kilogram")],
    )
    assert [item for item in different_names if item["basis"] == "attribute_structure"] == []
    coincidence = [item for item in different_names if item["basis"] == "value_coincidence"][0]
    assert coincidence["status"] == "candidate"
    assert set(coincidence["entity_ids"]) == {"試料A", "試料B"}
    different_units = ConceptLedger().observe(
        _graph_with({"試料A": [], "試料B": []}),
        [_attribute("試料A", "length", 12, "centimetre"), _attribute("試料B", "length", 12, "millimetre")],
    )
    assert [item for item in different_units if item["basis"] == "attribute_structure"] == []
    partial = ConceptLedger().observe(
        _graph_with({"試料A": [], "試料B": []}),
        [
            _attribute("試料A", "temperature", 18, "degree_celsius"),
            _attribute("試料A", "length", 12, "centimetre"),
            _attribute("試料B", "temperature", 19, "degree_celsius"),
        ],
    )
    assert [item for item in partial if item["basis"] == "attribute_structure"] == []


def test_pipeline_passes_attributes_into_concept_candidates():
    result = PerceptionOrchestrator().run_text(
        "試料Aの温度は18度である。試料Bの温度は30度である。",
        source_id="group",
    ).to_dict()
    structure = [item for item in result["concepts"] if item.get("basis") == "attribute_structure"]
    assert len(structure) == 1
    names = {
        node["normalized_name"]
        for node in result["graph"]["nodes"]
        if node["node_id"] in structure[0]["entity_ids"]
    }
    assert names == {"試料A", "試料B"}
    assert structure[0]["status"] == "candidate"
    assert all(item.get("uncertainty") != "CONFIRMED" for item in result["attributes"])


def test_generalization_splits_do_not_leak_and_eval_is_held_out():
    documents = datasets_in(DATA)
    assert {item["split"] for item in documents} == {"train", "dev", "eval", "stress"}
    assert find_leakage(documents) == []
    for document in documents:
        assert validate_dataset(document) == []
        assert document["rules_adjusted_on_this_split"] is False
        assert document["annotation_status"] == "human_reviewed"
    planted = [dict(documents[0]), json.loads(json.dumps(documents[1]))]
    planted[1]["split"] = "train"
    planted[1]["cases"] = documents[0]["cases"]
    assert find_leakage(planted)
    broken = dict(documents[0])
    broken["content_hash"] = "0" * 64
    assert validate_dataset(broken)
    with pytest.raises(ValueError):
        evaluate_path(PerceptionOrchestrator(), DATA / "train.json")
    report = evaluate_path(PerceptionOrchestrator(), DATA / "eval.json")
    assert report["dataset_id"] == "upl-generalization-eval-1"
    assert report["held_out"] is True
    assert report["extraction_method"] == EXTRACTION_METHOD
    assert report["rules_adjusted_on_this_split"] is False
    assert report["leakage"] == []
    assert report["scope"].startswith("controlled synthetic")
    for key in ("precision", "recall", "f1", "exact_match", "entity_f1", "attribute_f1", "relation_f1", "temporal_f1"):
        assert isinstance(report["metrics"][key], float)
    assert report["metrics"]["ambiguity_detection"] == 1
    assert report["metrics"]["unknown_detection"] == 1
    assert report["metrics"]["unsupported_claim_rate"] == 0
    assert report["metrics"]["contradiction_detection"] == 1
    by_case = {}
    for error in report["errors"]:
        assert {"error_id", "source_document_id", "expected", "actual", "error_category", "severity", "affected_node_ids", "affected_edge_ids", "explanation"} <= set(error)
        by_case.setdefault(error["source_document_id"], set()).add(error["error_category"])
    assert "Entity Miss" in by_case["gen-unknown-syntax"]
    assert "Unknown Misclassification" in by_case["gen-unknown-predicate"]
    assert "Negation Error" not in by_case.get("gen-negation", set())
    assert "Provenance Missing" not in {error["error_category"] for error in report["errors"]}


def test_classifier_covers_direction_negation_and_provenance():
    case = {
        "id": "hand",
        "expect_uncertainty": "AMBIGUOUS",
        "entities": [{"normalized_name": "川岸", "entity_type": "place"}, {"normalized_name": "金融機関", "entity_type": "organization"}],
        "attributes": [{"subject": "試料", "name": "temperature", "value": 1, "unit": "degree_celsius", "polarity": "negative"}],
        "relations": [{"subject": "A", "predicate": "inside", "object": "B", "polarity": "positive"}],
        "temporals": [{"kind": "absolute", "value": "2000-01-01"}],
    }
    prediction = {
        "entities": [{"normalized_name": "金融機関", "entity_type": "organization", "uncertainty": "SUPPORTED", "provenance": {}}],
        "attributes": [{"subject": "試料", "name": "temperature", "value": 1, "unit": "degree_celsius", "polarity": "positive", "provenance": {"source_id": "hand"}}],
        "relations": [{"subject": "B", "predicate": "inside", "object": "A", "polarity": "positive", "provenance": {"source_id": "hand"}}],
        "temporals": [],
        "hypotheses": [{"causal_claim": True, "hypothesis_id": "h", "validation_status": "temporal_precedence_only"}],
        "graph": {"nodes": [], "edges": []},
    }
    categories = {item["error_category"] for item in classify_case(case, prediction)}
    assert {
        "Entity Miss",
        "Ambiguity Collapse",
        "Negation Error",
        "Relation Direction Error",
        "Temporal Error",
        "Unsupported Causal Claim",
        "Provenance Missing",
    } <= categories


def test_calibration_stays_unfitted_until_the_calibration_split_is_large_enough():
    document = load_dataset(CALIBRATION)
    assert document["split"] == "calibration"
    fitted = calibration_report(
        document["rows"],
        split="calibration",
        slot="extraction_confidence",
        dataset_id=document["dataset_id"],
        method=EXTRACTION_METHOD,
        version="1",
    )
    assert fitted["calibrated"] is False
    assert fitted["probability_interpretation"] is False
    assert fitted["kind"] == "derived"
    assert fitted["expected_calibration_error"] == pytest.approx(0.75)
    assert fitted["brier_score"] == pytest.approx(0.5625)
    assert fitted["reliability_diagram"]
    thin = calibration_report(document["rows"], split="calibration", slot="relation_confidence", dataset_id="x", method="upl-rules", version="1")
    assert thin["expected_calibration_error"] is None
    assert thin["brier_score"] is None
    refused = calibration_report(document["rows"], split="eval", slot="extraction_confidence", dataset_id="x", method="upl-rules", version="1")
    assert refused["kind"] == "unavailable"
    assert expected_calibration_error([], split="eval")["kind"] == "unavailable"


def test_graph_conflicts_remain_and_record_their_origin():
    graph = KnowledgeGraph()
    graph.add_node("a", normalized_name="A", entity_type="physical_object", source_id="s")
    graph.add_node("b", normalized_name="B", entity_type="physical_object", source_id="s")
    graph.add_edge("ab", "a", "before", "b", source_id="s", subject_name="A")
    graph.add_edge("ba", "b", "before", "a", source_id="s", subject_name="B")
    graph.add_edge("dangling", "a", "to", "missing", source_id="s")
    cycled = validate(graph, {"attributes": [], "relations": [], "hypotheses": []})
    categories = {item["category"] for item in cycled["problems"]}
    assert "Cyclic Reference" in categories
    assert "Dangling Reference" in categories
    assert set(graph.nodes) == {"a", "b"}
    assert "dangling" in graph.edges
    graph.retire("b", "stale")
    retired = validate(graph, {"attributes": [], "relations": [], "hypotheses": []})
    assert any(item["category"] == "Retired Node Reference" for item in retired["problems"])
    assert graph.edges["ab"]["target"] == "b"
    bare = KnowledgeGraph()
    bare.add_node("only", normalized_name="only", entity_type="unknown")
    missing = validate(bare, {"attributes": [], "relations": [], "hypotheses": []})
    assert any(item["category"] == "Provenance Missing" for item in missing["problems"])
    swapped = KnowledgeGraph()
    swapped.add_node("a", normalized_name="A", entity_type="place", source_id="s")
    swapped.add_node("b", normalized_name="B", entity_type="place", source_id="s")
    swapped.add_edge("e", "a", "located_at", "b", source_id="s", subject_name="B")
    assert any(item["category"] == "Invalid Relation Direction" for item in validate(swapped, {"attributes": [], "relations": [], "hypotheses": []})["problems"])
    conflict = PerceptionOrchestrator().run_text("試料Iの温度は10度である。試料Iの温度は70度である。", source_id="conflict").to_dict()
    assert conflict["validation"]["resolution_state"] == "unresolved"
    assert len(conflict["attributes"]) == 2
    assert conflict["validation"]["problems"][0]["category"] == "Attribute Mismatch"
    before = KnowledgeGraph()
    before.add_node("n", normalized_name="N", entity_type="unknown")
    after = KnowledgeGraph()
    after.add_node("n", normalized_name="N", entity_type="place")
    change = diff(before, after, reason="label evidence", origin="reviewer")
    assert change["reason"] == "label evidence"
    assert change["origin"] == "reviewer"
    assert change["changed_nodes"] == ["n"]


def test_stress_stops_without_a_partial_success_graph():
    empty = PerceptionOrchestrator().run_text("  ", source_id="empty")
    assert empty.ok is False
    assert empty.failed_step == "ingestion"
    assert empty.graph is None
    limited = PerceptionOrchestrator({"max_entities": 1}).run_text("ミナは神戸に住む。", source_id="entities")
    assert limited.ok is False
    assert limited.failed_step == "extraction"
    assert limited.graph is None
    relations = PerceptionOrchestrator({"max_relations": 0}).run_text("ミナは神戸に住む。", source_id="relations")
    assert relations.ok is False
    assert relations.graph is None
    edges = PerceptionOrchestrator({"max_edges": 0}).run_text("ミナは神戸に住む。", source_id="edges")
    assert edges.ok is False
    assert edges.failed_step == "graph"
    assert edges.graph is None
    timed = PerceptionOrchestrator({"timeout_s": 0}).run_text("大阪は都市である。", source_id="time")
    assert timed.ok is False
    assert timed.graph is None
    malformed = PerceptionOrchestrator().run_text("2020-13-40に点検が始まった。", source_id="bad-time").to_dict()
    assert malformed["ok"] is True
    assert all(item["uncertainty"] != "CONFIRMED" for item in malformed["entities"] + malformed["temporals"])
    repeated = PerceptionOrchestrator()
    first = repeated.run_text("室蘭は都市である。", source_id="r1")
    second = repeated.run_text("室蘭は都市である。", source_id="r2")
    assert first.ok and second.ok
    assert first.graph["nodes"][0]["normalized_name"] == "室蘭"
    normalized = normalize(load_text("e\u0301", source_id="unicode", max_chars=20))
    assert normalized.normalized_content == unicodedata.normalize("NFC", "e\u0301")
    stress = evaluate_path(PerceptionOrchestrator(), DATA / "stress.json", require_eval=False)
    assert stress["metrics"]["f1"] is None
    assert stress["held_out"] is False


def test_performance_samples_are_labeled_and_repeatable():
    assert summarize_samples([1.0])["standard_deviation"] is None
    measured = measure_pipeline(PerceptionOrchestrator(), ["大阪は都市である。"], repeats=5)
    assert measured["ok"] is True
    assert measured["total_pipeline_latency_s"]["n"] == 5
    assert measured["total_pipeline_latency_s"]["standard_deviation"] is not None
    assert measured["total_pipeline_latency_s"]["kind"] == "measured"
    assert measured["documents_per_second"]["kind"] == "derived"
    assert measured["input_characters"]["kind"] == "measured"
    assert "peak" not in measured["rss_after"]["note"].lower()
    assert measured["entity_extraction_latency_s"]["kind"] == "measured"
    assert measured["relation_extraction_latency_s"]["kind"] == "measured"
    assert measured["graph_construction_latency_s"]["kind"] == "measured"


def test_video_is_unrecognized_and_commands_keep_eval_separate(tmp_path):
    path = tmp_path / "clip.bin"
    path.write_bytes(b"not-a-video")
    video = load_video(path, max_bytes=1000)
    assert video.metadata["recognition_status"] == "unsupported"
    assert video.metadata["frames"] is None
    assert video.metadata["recognized_objects"] is None
    assert video.metadata["transcript"] is None
    assert main(["dataset", "validate", str(DATA)]) == 0
    assert main(["dataset", "inspect", str(DATA / "eval.json")]) == 0
    assert main(["benchmark", "--repeats", "2", "--text", "奈良は都市である。"]) == 0
    report_dir = tmp_path / "reports"
    assert main(["analyze-errors", str(DATA / "eval.json"), "--report-dir", str(report_dir)]) == 0
    written = list(report_dir.glob("*.json"))
    assert written
    assert json.loads(written[0].read_text(encoding="utf-8"))["held_out"] is True
    graph = KnowledgeGraph()
    graph.add_node("a", normalized_name="大阪", entity_type="place", source_id="s")
    graph.add_node("b", normalized_name="神戸", entity_type="place", source_id="s")
    graph.add_edge("e", "a", "located_at", "b", source_id="s", subject_name="大阪")
    saved = tmp_path / "graph.json"
    graph.save(saved)
    assert main(["graph", "validate", str(saved)]) == 0


def test_frozen_files_and_default_configuration_hash_are_unchanged():
    for relative, digest in FROZEN.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
    assert configuration_hash(load_default()) == "7c0bd7ec8733a863da1d2946fb4e6745f37fb11612988fcc68f90dfbec732e43"
    manager = json.loads((ROOT / "ultra_manager/config/default.json").read_text(encoding="utf-8"))
    from ultra_manager.oku_runtime.identity import configuration_hash as runtime_hash
    assert runtime_hash(manager) == "6e78695d00ed8450f61aa57d6ee276dc6a0271ef64b810813bede53bdeb1c2a4"

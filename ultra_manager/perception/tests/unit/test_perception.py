"""Ingestion, extraction, graphs, learning, and scores."""

from __future__ import annotations

import json
import struct
import wave
import zlib
from pathlib import Path

import pytest

from ultra_manager.perception.evaluation.benchmark import run_benchmark
from ultra_manager.perception.evaluation.calibration import expected_calibration_error
from ultra_manager.perception.evaluation.extraction_metrics import score_documents
from ultra_manager.perception.grounding.confidence import summarize
from ultra_manager.perception.grounding.uncertainty import label_of
from ultra_manager.perception.ingestion.audio.loader import load_audio
from ultra_manager.perception.ingestion.image.loader import load_image
from ultra_manager.perception.ingestion.registry import builtin_registry
from ultra_manager.perception.ingestion.sensor.loader import load_sensor_file
from ultra_manager.perception.ingestion.text.loader import load_text
from ultra_manager.perception.ingestion.text.normalizer import normalize
from ultra_manager.perception.ingestion.text.sentence_segmenter import segment
from ultra_manager.perception.learning.concept_induction import ConceptLedger
from ultra_manager.perception.learning.novelty_detection import detect
from ultra_manager.perception.learning.structure_revision import RevisionLog
from ultra_manager.perception.limits import load_default
from ultra_manager.perception.pipeline.orchestrator import PerceptionOrchestrator
from ultra_manager.perception.records import PerceptionError, Uncertainty
from ultra_manager.perception.structure.causal_hypothesis import CausalStore
from ultra_manager.perception.structure.knowledge_graph import GraphError, KnowledgeGraph


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_normalizer_keeps_paragraphs_and_does_not_casefold():
    document = load_text("Alpha\r\n\r\nbeta  \n", source_id="t", max_chars=1000)
    normalized = normalize(document)
    assert normalized.original_text.startswith("Alpha")
    assert "Alpha" in normalized.normalized_content
    assert normalized.metadata["normalization"] == "NFC"
    assert normalized.metadata["paragraph_count"] == 2
    spans = segment("大阪は都市である。次の文である。")
    assert len(spans) == 2
    assert spans[0].text == "大阪は都市である。"


def test_entity_attribute_relation_and_time_extraction():
    orchestrator = PerceptionOrchestrator()
    place = orchestrator.run_text("大阪は都市である。", source_id="place")
    assert place.ok
    assert place.to_dict()["entities"][0]["entity_type"] == "place"
    assert place.to_dict()["entities"][0]["uncertainty"] == "SUPPORTED"
    measured = orchestrator.run_text("試料Cの温度は18度ではない。", source_id="neg")
    attribute = measured.to_dict()["attributes"][0]
    assert attribute["value"] == 18
    assert attribute["unit"] == "degree_celsius"
    assert attribute["raw_unit"] == "度"
    assert attribute["polarity"] == "negative"
    assert attribute["uncertainty"] == "REFUTED"
    ambiguous = orchestrator.run_text("バンクは川岸でも金融機関でもあり得る。", source_id="amb")
    assert {item["normalized_name"] for item in ambiguous.to_dict()["entities"]} == {"川岸", "金融機関"}
    assert all(item["uncertainty"] == "AMBIGUOUS" for item in ambiguous.to_dict()["entities"])
    timed = orchestrator.run_text("2020-05-01に測定が始まった。その2日後に終了した。", source_id="time")
    observed = [item for item in timed.to_dict()["temporals"] if item["observed"]]
    inferred = [item for item in timed.to_dict()["temporals"] if item["kind"] == "inferred"]
    assert {item["value"] for item in observed} == {"2020-05-01", "2 day"}
    assert inferred[0]["value"] == "2020-05-03"
    assert inferred[0]["uncertainty"] == "INFERRED"
    unknown = orchestrator.run_text("時刻はあしたかもしれない。", source_id="when")
    assert unknown.to_dict()["temporals"][0]["value"] is None
    assert unknown.to_dict()["temporals"][0]["uncertainty"] == "UNKNOWN"


def test_relation_direction_and_ungrounded_unit():
    result = PerceptionOrchestrator().run_text(
        "基板Aは筐体Bの内部に存在する。物体Aの温度は25個である。",
        source_id="rel",
    ).to_dict()
    relation = result["relations"][0]
    assert relation["predicate"] == "located_inside"
    assert relation["direction"] == "subject_to_object"
    assert relation["subject"] == "基板A"
    assert relation["object"] == "筐体B"
    raw = [item for item in result["attributes"] if item["raw_unit"] == "個"][0]
    assert raw["unit_valid"] is False
    assert raw["unit"] is None


def test_grounding_provenance_and_uncalibrated_confidence():
    result = PerceptionOrchestrator().run_text("大阪は都市である。", source_id="src-1", timestamp="2020-01-01T00:00:00Z").to_dict()
    provenance = result["entities"][0]["provenance"]
    assert provenance["source_id"] == "src-1"
    assert provenance["source_timestamp"] == "2020-01-01T00:00:00Z"
    assert provenance["extraction_model"] == "upl-rules"
    summary = summarize(result["entities"])
    assert summary["calibrated"] is False
    assert label_of(result["entities"][0]) == Uncertainty.SUPPORTED.value
    with pytest.raises(ValueError):
        summarize([{"confidence": {"calibrated": True}}])


def test_graphs_events_and_causal_status():
    graph = KnowledgeGraph()
    graph.add_node("n1", normalized_name="大阪", entity_type="place")
    with pytest.raises(GraphError):
        graph.add_node("n1", normalized_name="大阪", entity_type="place")
    graph.add_edge("e1", "n1", "located_at", "missing")
    assert graph.find_edges(predicate="located_at")
    saved = graph.to_dict()
    assert saved["format_version"] == 1
    result = PerceptionOrchestrator().run_text("警報のあと停止が起きた。因果は不明である。", source_id="cause").to_dict()
    hypothesis = result["hypotheses"][0]
    assert hypothesis["validation_status"] == "not_identified"
    assert hypothesis["causal_claim"] is False
    assert hypothesis["uncertainty"] == "HYPOTHESIS"
    assert result["event_graph"]["links"] == [] or result["event_graph"]["links"][0]["causal_claim"] is False
    store = CausalStore()
    with pytest.raises(GraphError):
        store.add({
            "hypothesis_id": "bad",
            "validation_status": "experimentally_supported",
            "experiment_ids": [],
            "causal_claim": False,
        })


def test_concepts_novelty_and_revision_history():
    result = PerceptionOrchestrator().run_text("クォークスロットは対象である。", source_id="new").to_dict()
    assert result["entities"][0]["entity_type"] == "unknown"
    assert result["concepts"][0]["status"] == "candidate"
    fresh = ConceptLedger()
    graph = KnowledgeGraph()
    graph.add_node("u", normalized_name="クォークスロット", entity_type="unknown")
    created = fresh.observe(graph)
    assert created[0]["status"] == "candidate"
    promoted = fresh.promote(created[0]["candidate_id"], human_confirmed=True, reviewer="reviewer")
    assert promoted["status"] == "promoted"
    assert fresh.history
    notes = detect({"relations": [{"predicate": "lives_in", "confidence": {"calibrated": False}}], "attributes": [], "problems": []}, known_predicates=set(), known_attributes=set())
    assert notes[0]["novelty"] == 1.0
    assert notes[0]["correctness"] == "unknown"
    log = RevisionLog()
    store = CausalStore()
    store.add({
        "hypothesis_id": "h1",
        "validation_status": "temporal_precedence_only",
        "causal_claim": False,
        "supporting_evidence": [],
        "contradicting_evidence": [],
    })
    log.refute(store, "h1", "evidence-1")
    assert store.hypotheses["h1"]["validation_status"] == "refuted"
    assert log.entries[0]["before"]["validation_status"] == "temporal_precedence_only"
    log.reclassify(graph, "u", "abstract_concept", "manual split")
    assert graph.nodes["u"]["previous_entity_type"] == "unknown"
    assert graph.nodes["u"]["retired"] is False


def test_eval_scores_are_computed_and_dev_is_not_the_reported_split():
    orchestrator = PerceptionOrchestrator()
    report = run_benchmark(orchestrator, FIXTURES / "eval.json")
    assert report["dataset_version"] == "upl-synthetic-eval-1"
    assert report["extraction_method"] == "upl-rules"
    assert report["metrics"]["f1"] == 1
    assert report["metrics"]["precision"] == 1
    assert report["metrics"]["recall"] == 1
    assert report["processing_time_s"]["kind"] == "measured"
    assert report["scope"].startswith("controlled synthetic")
    assert expected_calibration_error([], split="eval")["kind"] == "unavailable"
    with pytest.raises(ValueError):
        run_benchmark(orchestrator, FIXTURES / "dev.json")
    empty = score_documents([], [])
    assert empty["f1"] is None


def test_image_sensor_and_audio_do_not_invent_recognition(tmp_path):
    png = _png(2, 3)
    image_path = tmp_path / "dot.png"
    image_path.write_bytes(png)
    image = load_image(image_path, max_bytes=100000)
    assert image.metadata["width"] == 2
    assert image.metadata["height"] == 3
    assert image.metadata["recognition_status"] == "unsupported"
    assert image.metadata["recognized_objects"] is None
    sensor = load_sensor_file(FIXTURES / "sensor.csv", max_bytes=100000)
    assert sensor.metadata["missing_count"] == 1
    flagged = [point for point in sensor.metadata["points"] if point["outlier_candidate"]]
    assert len(flagged) == 1
    assert flagged[0]["confirmed_anomaly"] is False
    audio_path = tmp_path / "tone.wav"
    with wave.open(str(audio_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * 8)
    audio = load_audio(audio_path, max_bytes=100000)
    assert audio.metadata["transcript"] is None
    assert audio.metadata["recognition_status"] == "unsupported"
    assert "audio" in builtin_registry().names()
    assert load_default()["external_models"] is False


def test_modules_do_not_cycle_upwards():
    import ast

    root = Path(__file__).resolve().parents[2]
    banned = {
        "ingestion": ("representation", "grounding", "structure", "learning", "evaluation", "pipeline", "adapters", "core"),
        "representation": ("grounding", "structure", "learning", "evaluation", "pipeline", "adapters", "core"),
        "grounding": ("structure", "learning", "evaluation", "pipeline", "adapters", "core"),
        "structure": ("learning", "evaluation", "pipeline", "adapters", "core"),
        "learning": ("evaluation", "pipeline", "adapters", "core"),
        "evaluation": ("pipeline", "adapters", "core"),
        "pipeline": ("adapters", "core"),
        "adapters": ("core",),
    }
    for package, names in banned.items():
        for path in (root / package).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            modules = []
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    modules.append(node.module)
                elif isinstance(node, ast.Import):
                    modules.extend(alias.name for alias in node.names)
            for module in modules:
                for name in names:
                    assert f"ultra_manager.perception.{name}" not in module
                    assert not module.startswith(f"ultra_manager.{name}") or name == "core" and False
                    if name == "core":
                        assert not module.startswith("ultra_manager.core")
                    if name != "core":
                        assert not module.startswith(f"ultra_manager.perception.{name}")


def _png(width: int, height: int) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + b"\x00\x00\x00" * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

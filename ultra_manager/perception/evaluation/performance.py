"""Repeated latency and RSS samples. RSS is a sample, not a peak."""

from __future__ import annotations

import time

from ultra_manager.perception.evaluation.statistics import summarize_samples


def measure_pipeline(orchestrator, texts: list[str], *, repeats: int = 5) -> dict:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    totals = []
    entities = []
    relations = []
    graphs = []
    rss_before = []
    rss_after = []
    node_counts = []
    edge_counts = []
    characters = 0
    documents = 0
    for _ in range(repeats):
        started = time.perf_counter()
        last = None
        for index, text in enumerate(texts):
            last = orchestrator.run_text(text, source_id=f"perf-{index}").to_dict()
            if not last["ok"]:
                return {
                    "ok": False,
                    "failed_step": last["failed_step"],
                    "error": last["error"],
                    "documents_per_second": None,
                    "characters_per_second": None,
                    "note": "a failed run is not included in the latency summary",
                }
            stage = last["stage_seconds"]
            entities.append(stage["entity_extraction"]["value"])
            relations.append(stage["relation_extraction"]["value"])
            graphs.append(stage["graph_construction"]["value"])
            if stage["entity_extraction"]["kind"] != "measured":
                return {"ok": False, "note": "entity extraction time was not measured"}
        totals.append(time.perf_counter() - started)
        documents += len(texts)
        characters += sum(len(text) for text in texts)
        rss_before.append(last["rss_before"])
        rss_after.append(last["rss_after"])
        node_counts.append(len((last.get("graph") or {}).get("nodes", [])))
        edge_counts.append(len((last.get("graph") or {}).get("edges", [])))
    mean_total = sum(totals) / len(totals)
    return {
        "ok": True,
        "repeats": repeats,
        "documents": len(texts),
        "input_characters": {"value": sum(len(text) for text in texts), "kind": "measured", "unit": "characters"},
        "input_bytes": {"value": sum(len(text.encode("utf-8")) for text in texts), "kind": "measured", "unit": "bytes"},
        "documents_per_second": _derived(None if mean_total == 0 else len(texts) / mean_total, "documents / mean total seconds"),
        "characters_per_second": _derived(None if mean_total == 0 else sum(len(text) for text in texts) / mean_total, "characters / mean total seconds"),
        "entity_extraction_latency_s": summarize_samples(entities),
        "relation_extraction_latency_s": summarize_samples(relations),
        "graph_construction_latency_s": summarize_samples(graphs),
        "total_pipeline_latency_s": summarize_samples(totals),
        "output_node_count": summarize_samples([float(item) for item in node_counts]),
        "output_edge_count": summarize_samples([float(item) for item in edge_counts]),
        "rss_before": _rss(rss_before),
        "rss_after": _rss(rss_after),
        "note": "latency values are measured samples; RSS values are process RSS samples",
    }


def _derived(value: float | None, derivation: str) -> dict:
    if value is None:
        return {"value": None, "kind": "unavailable", "derivation": derivation}
    return {"value": value, "kind": "derived", "derivation": derivation}


def _rss(samples: list[dict]) -> dict:
    measured = [float(item["value"]) for item in samples if item.get("kind") == "measured" and item.get("value") is not None]
    summary = summarize_samples(measured)
    summary["unit"] = "bytes"
    summary["note"] = "process RSS sample"
    if not measured:
        summary["kind"] = "unavailable"
        summary["note"] = "RSS sample unavailable"
    return summary

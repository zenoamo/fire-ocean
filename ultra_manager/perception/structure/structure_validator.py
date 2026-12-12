"""Consistency checks. Conflicts are reported and both sides are kept."""

from __future__ import annotations

from ultra_manager.perception.structure.graph_reliability import contradiction_records, reliability_problems
from ultra_manager.perception.structure.knowledge_graph import KnowledgeGraph


def validate(graph: KnowledgeGraph, bundle: dict) -> dict:
    problems = []
    attributes = [item for item in bundle.get("attributes", []) if item.get("polarity") == "positive"]
    grouped: dict[tuple, list] = {}
    for item in attributes:
        grouped.setdefault((item["subject"], item["name"]), []).append(item)
    for key, items in grouped.items():
        signatures = {(item["value"], item.get("unit")) for item in items}
        if len(signatures) > 1:
            problems.append({"category": "Attribute Mismatch", "subject": key[0], "name": key[1], "values": sorted(map(str, signatures))})
    names = {node.get("normalized_name") for node in graph.nodes.values()}
    for relation in bundle.get("relations", []):
        if relation["subject"] not in names or relation["object"] not in names:
            problems.append({"category": "Unknown Entity", "relation_id": relation["relation_id"]})
    for hypothesis in bundle.get("hypotheses", []):
        if hypothesis.get("validation_status") == "experimentally_supported" and not hypothesis.get("experiment_ids"):
            problems.append({"category": "Unsupported Causal Claim", "hypothesis_id": hypothesis["hypothesis_id"]})
        if hypothesis.get("causal_claim") is True and hypothesis.get("validation_status") != "experimentally_supported":
            problems.append({"category": "Unsupported Causal Claim", "hypothesis_id": hypothesis["hypothesis_id"]})
    problems.extend(reliability_problems(graph))
    contradictions = contradiction_records(bundle)
    problems.extend(contradictions)
    return {
        "ok": not problems,
        "problems": problems,
        "contradictions": contradictions,
        "resolution_state": "unresolved" if contradictions else "none",
    }

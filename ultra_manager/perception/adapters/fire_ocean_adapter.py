"""Copy positive relations into a new Fire Ocean graph.

The reservoir and its update rule are not called. Triple.confidence
receives the uncalibrated rule strength and is not a probability.
Causal hypotheses are not copied as causes.
"""

from __future__ import annotations

from fire_ocean.graph import RelationGraph, Triple


def to_relation_graph(run: dict) -> dict:
    graph = RelationGraph()
    copied = []
    for relation in run.get("relations", []):
        if relation.get("polarity") != "positive":
            continue
        if relation.get("uncertainty") in {"REFUTED", "UNKNOWN"}:
            continue
        score = (relation.get("confidence") or {}).get("relation_confidence")
        confidence = 0.0 if not isinstance(score, (int, float)) else max(0.0, min(1.0, float(score)))
        triple = Triple(relation["subject"], relation["predicate"], relation["object"], inferred=True, confidence=confidence)
        graph.add(triple)
        copied.append({"subject": triple.subject, "relation": triple.relation, "object": triple.obj, "inferred": True})
    return {
        "graph": graph,
        "triples": copied,
        "causal_claim": False,
        "confidence_meaning": "uncalibrated rule strength copied into Triple.confidence; not a probability",
        "hypotheses_not_copied": [item["hypothesis_id"] for item in run.get("hypotheses", [])],
    }

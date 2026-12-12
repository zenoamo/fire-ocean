"""Name disagreements with a gold case. This does not judge real-world truth."""

from __future__ import annotations

from ultra_manager.perception.evaluation.error_analysis.classify import classify_case
from ultra_manager.perception.evaluation.error_analysis.report import write_error_report

__all__ = ["analyze", "classify_case", "write_error_report"]


def analyze(case: dict, prediction: dict) -> list[dict]:
    found = []
    gold_entities = {(row["normalized_name"], row["entity_type"]) for row in case.get("entities", [])}
    pred_entities = {(row["normalized_name"], row["entity_type"]) for row in prediction["entities"]}
    for name, kind in gold_entities - pred_entities:
        found.append({"category": "Entity Missing", "name": name, "entity_type": kind})
    for name, kind in pred_entities - gold_entities:
        found.append({"category": "Entity Hallucination", "name": name, "entity_type": kind})
    gold_relations = {(row["subject"], row["predicate"], row["object"]) for row in case.get("relations", [])}
    pred_relations = {(row["subject"], row["predicate"], row["object"]) for row in prediction["relations"]}
    for subject, predicate, obj in pred_relations - gold_relations:
        reversed_hit = (obj, predicate, subject) in gold_relations
        found.append({"category": "Wrong Direction" if reversed_hit else "Incorrect Relation", "subject": subject, "predicate": predicate, "object": obj})
    gold_attributes = {(row["subject"], row["name"], row["value"], row.get("unit"), row["polarity"]) for row in case.get("attributes", [])}
    pred_attributes = {(row["subject"], row["name"], row["value"], row.get("unit"), row["polarity"]) for row in prediction["attributes"]}
    if gold_attributes != pred_attributes and (gold_attributes or pred_attributes):
        found.append({"category": "Attribute Mismatch", "gold": sorted(map(str, gold_attributes)), "predicted": sorted(map(str, pred_attributes))})
    gold_time = {(row["kind"], row["value"]) for row in case.get("temporals", [])}
    pred_time = {
        (row["kind"], row["value"])
        for row in prediction["temporals"]
        if row.get("observed") is True and row.get("value") is not None
    }
    if gold_time != pred_time and (gold_time or pred_time):
        found.append({"category": "Temporal Error", "gold": sorted(map(str, gold_time)), "predicted": sorted(map(str, pred_time))})
    if case.get("expect_uncertainty") == "AMBIGUOUS":
        if not any(row["uncertainty"] == "AMBIGUOUS" for row in prediction["entities"]):
            found.append({"category": "Ambiguity Failure"})
    for hypothesis in prediction.get("hypotheses", []):
        if hypothesis.get("validation_status") == "experimentally_supported" and not hypothesis.get("experiment_ids"):
            found.append({"category": "Unsupported Causal Claim", "hypothesis_id": hypothesis["hypothesis_id"]})
        if hypothesis.get("causal_claim") is True:
            found.append({"category": "Unsupported Causal Claim", "hypothesis_id": hypothesis["hypothesis_id"]})
    return found

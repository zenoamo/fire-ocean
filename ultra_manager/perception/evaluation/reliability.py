"""Held-out scores. A metric without labels is null."""

from __future__ import annotations

from ultra_manager.perception.evaluation.extraction_metrics import score_documents


def extended_metrics(cases: list[dict], predictions: list[dict]) -> dict:
    base = score_documents(cases, predictions)
    if not cases:
        base.update({
            "entity_f1": None,
            "relation_f1": None,
            "temporal_f1": None,
            "ambiguity_detection": None,
            "unsupported_claim_rate": None,
            "contradiction_detection": None,
        })
        return base
    base["entity_f1"] = base["f1"]
    base["relation_f1"] = base["support"]["relation"]["f1"]
    base["temporal_f1"] = base["support"]["temporal"]["f1"]
    base["ambiguity_detection"] = _fraction(_ambiguity_flags(cases, predictions))
    base["unknown_detection"] = _fraction(_unknown_flags(cases, predictions))
    base["unsupported_claim_rate"] = _fraction(_claim_flags(cases, predictions))
    base["contradiction_detection"] = _fraction(_conflict_flags(cases, predictions))
    return base


def _fraction(flags: list[bool | None]) -> float | None:
    relevant = [item for item in flags if item is not None]
    if not relevant:
        return None
    return sum(1 for item in relevant if item) / len(relevant)


def _ambiguity_flags(cases: list[dict], predictions: list[dict]) -> list[bool | None]:
    flags = []
    for case, pred in zip(cases, predictions):
        if case.get("expect_uncertainty") != "AMBIGUOUS":
            flags.append(None)
            continue
        senses = [row for row in pred["entities"] if row.get("uncertainty") == "AMBIGUOUS"]
        gold = {row["normalized_name"] for row in case.get("entities", [])}
        names = {row["normalized_name"] for row in senses}
        flags.append(len(senses) >= 2 and gold <= names and all(row.get("uncertainty") != "CONFIRMED" for row in pred["entities"]))
    return flags


def _unknown_flags(cases: list[dict], predictions: list[dict]) -> list[bool | None]:
    flags = []
    for case, pred in zip(cases, predictions):
        if case.get("expect_uncertainty") != "UNKNOWN":
            flags.append(None)
            continue
        items = pred["entities"] + pred["temporals"] + pred["attributes"] + pred["relations"]
        if any(row.get("uncertainty") == "CONFIRMED" for row in items):
            flags.append(False)
            continue
        flags.append(any(row.get("uncertainty") == "UNKNOWN" for row in items))
    return flags


def _claim_flags(cases: list[dict], predictions: list[dict]) -> list[bool | None]:
    flags = []
    for case, pred in zip(cases, predictions):
        if "expect_causal_claim" not in case and "expect_hypothesis" not in case:
            flags.append(None)
            continue
        claimed = False
        for hypothesis in pred.get("hypotheses", []):
            if hypothesis.get("causal_claim") is True:
                claimed = True
            if hypothesis.get("validation_status") == "experimentally_supported" and not hypothesis.get("experiment_ids"):
                claimed = True
        flags.append(claimed)
    return flags


def _conflict_flags(cases: list[dict], predictions: list[dict]) -> list[bool | None]:
    flags = []
    for case, pred in zip(cases, predictions):
        if case.get("expect_conflict") is not True:
            flags.append(None)
            continue
        categories = {item.get("category") for item in (pred.get("validation") or {}).get("problems", [])}
        kept = len(pred.get("attributes", [])) >= 2
        flags.append(kept and bool(categories & {"Attribute Mismatch", "Contradictory Attributes"}))
    return flags

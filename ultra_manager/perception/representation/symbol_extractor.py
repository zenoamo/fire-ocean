"""Assign symbol ids. The same surface can name more than one concept."""

from __future__ import annotations

from ultra_manager.perception.records import stable_id


def symbolize(bundle: dict, source_id: str) -> list[dict]:
    symbols = []
    for entity in bundle["entities"]:
        symbols.append({
            "symbol_id": stable_id("sym", source_id, entity["entity_id"]),
            "kind": "Concept" if entity["entity_type"] in {"abstract_concept", "unknown"} else "Entity",
            "ref_id": entity["entity_id"],
            "surface_form": entity["surface_form"],
            "normalized_name": entity["normalized_name"],
            "uncertainty": entity["uncertainty"],
            "candidates": entity.get("candidates"),
        })
    for attribute in bundle["attributes"]:
        symbols.append({
            "symbol_id": stable_id("sym", source_id, attribute["attribute_id"]),
            "kind": "Attribute",
            "ref_id": attribute["attribute_id"],
            "surface_form": attribute["name"],
            "normalized_name": attribute["name"],
            "uncertainty": attribute["uncertainty"],
            "candidates": None,
        })
    for relation in bundle["relations"]:
        symbols.append({
            "symbol_id": stable_id("sym", source_id, relation["relation_id"]),
            "kind": "Relation",
            "ref_id": relation["relation_id"],
            "surface_form": relation["predicate"],
            "normalized_name": relation["predicate"],
            "uncertainty": relation["uncertainty"],
            "candidates": relation.get("candidates"),
        })
    for event in bundle["events"]:
        symbols.append({
            "symbol_id": stable_id("sym", source_id, event["event_id"]),
            "kind": "Event",
            "ref_id": event["event_id"],
            "surface_form": event["event_type"],
            "normalized_name": event["event_type"],
            "uncertainty": event["uncertainty_status"],
            "candidates": None,
        })
    for hypothesis in bundle["hypotheses"]:
        symbols.append({
            "symbol_id": stable_id("sym", source_id, hypothesis["hypothesis_id"]),
            "kind": "Hypothesis",
            "ref_id": hypothesis["hypothesis_id"],
            "surface_form": "causal_hypothesis",
            "normalized_name": hypothesis["validation_status"],
            "uncertainty": hypothesis["uncertainty"],
            "candidates": None,
        })
    return symbols

"""Novelty is not truth. A new edge can be wrong."""

from __future__ import annotations


def detect(bundle: dict, *, known_predicates: set[str], known_attributes: set[str]) -> list[dict]:
    found = []
    for relation in bundle.get("relations", []):
        novel = relation["predicate"] not in known_predicates
        found.append({
            "kind": "relation",
            "name": relation["predicate"],
            "novelty": 1.0 if novel else 0.0,
            "confidence": relation.get("confidence"),
            "correctness": "unknown",
            "note": "a high novelty score does not make the relation true",
        })
    for attribute in bundle.get("attributes", []):
        novel = attribute["name"] not in known_attributes
        found.append({
            "kind": "attribute",
            "name": attribute["name"],
            "novelty": 1.0 if novel else 0.0,
            "confidence": attribute.get("confidence"),
            "correctness": "unknown",
            "note": "a high novelty score does not make the attribute true",
        })
    for problem in bundle.get("problems", []):
        found.append({
            "kind": "inconsistency",
            "name": problem["category"],
            "novelty": 1.0,
            "confidence": None,
            "correctness": "unknown",
            "note": "inconsistency is not evidence for either side",
        })
    return found

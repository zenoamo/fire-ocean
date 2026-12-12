"""Surface ambiguity is kept as competing candidates."""

from __future__ import annotations

from ultra_manager.perception.records import Uncertainty


def ambiguous_entities(entities: list[dict]) -> list[dict]:
    return [item for item in entities if item.get("uncertainty") == Uncertainty.AMBIGUOUS.value]


def link_entities(entities: list[dict]) -> dict:
    groups: dict[str, list[str]] = {}
    for item in entities:
        groups.setdefault(item["surface_form"], []).append(item["entity_id"])
    return {
        surface: ids
        for surface, ids in groups.items()
        if len(ids) > 1
    }

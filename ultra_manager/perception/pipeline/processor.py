"""Fill a graph from grounded records. Missing endpoints stay missing."""

from __future__ import annotations

from ultra_manager.perception.structure.event_graph import EventGraph
from ultra_manager.perception.structure.knowledge_graph import KnowledgeGraph


def build_graph(bundle: dict, *, max_nodes: int, max_edges: int) -> KnowledgeGraph:
    graph = KnowledgeGraph(max_nodes=max_nodes, max_edges=max_edges)
    by_name: dict[str, str] = {}
    owned: dict[str, list[dict]] = {}
    for attribute in bundle.get("attributes", []):
        owned.setdefault(attribute["subject"], []).append(attribute)
    for entity in bundle["entities"]:
        graph.add_node(
            entity["entity_id"],
            kind="entity",
            normalized_name=entity["normalized_name"],
            entity_type=entity["entity_type"],
            surface_form=entity["surface_form"],
            uncertainty=entity["uncertainty"],
            source_id=(entity.get("provenance") or {}).get("source_id"),
        )
        rows = owned.get(entity["normalized_name"], [])
        graph.nodes[entity["entity_id"]]["attribute_names"] = sorted({row["name"] for row in rows})
        graph.nodes[entity["entity_id"]]["attributes"] = [
            {
                "name": row["name"],
                "value": row["value"],
                "unit": row.get("unit"),
                "raw_unit": row.get("raw_unit"),
                "unit_valid": row.get("unit_valid"),
                "polarity": row.get("polarity"),
            }
            for row in rows
        ]
        by_name.setdefault(entity["normalized_name"], entity["entity_id"])
    for relation in bundle["relations"]:
        source = by_name.get(relation["subject"])
        target = by_name.get(relation["object"])
        if source is None or target is None:
            continue
        graph.add_edge(
            relation["relation_id"],
            source,
            relation["predicate"],
            target,
            uncertainty=relation["uncertainty"],
            polarity=relation["polarity"],
            causal_claim=False,
            subject_name=relation["subject"],
            object_name=relation["object"],
            source_id=(relation.get("provenance") or {}).get("source_id"),
        )
    return graph


def build_events(bundle: dict) -> EventGraph:
    graph = EventGraph()
    ordered = []
    for event in bundle["events"]:
        graph.add_event(event)
        ordered.append(event["event_id"])
    if len(ordered) >= 2:
        graph.add_precedence(ordered[0], ordered[1])
    return graph

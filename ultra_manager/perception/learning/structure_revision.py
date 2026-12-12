"""Revise labels and keep the previous state in a log."""

from __future__ import annotations

import copy

from ultra_manager.perception.structure.causal_hypothesis import CausalStore
from ultra_manager.perception.structure.knowledge_graph import KnowledgeGraph, diff


class RevisionLog:
    def __init__(self) -> None:
        self.entries: list[dict] = []

    def support(self, store: CausalStore, hypothesis_id: str, evidence_id: str) -> dict:
        before = copy.deepcopy(store.hypotheses[hypothesis_id])
        item = store.hypotheses[hypothesis_id]
        item["supporting_evidence"] = [*item.get("supporting_evidence", []), evidence_id]
        self._record("support", before, item, evidence_id)
        return item

    def refute(self, store: CausalStore, hypothesis_id: str, evidence_id: str) -> dict:
        before = copy.deepcopy(store.hypotheses[hypothesis_id])
        item = store.refute(hypothesis_id, evidence_id)
        self._record("refute", before, item, evidence_id)
        return item

    def reclassify(self, graph: KnowledgeGraph, node_id: str, entity_type: str, reason: str) -> dict:
        before_graph = _snapshot(graph)
        node = graph.nodes[node_id]
        previous = node.get("entity_type")
        node["previous_entity_type"] = previous
        node["entity_type"] = entity_type
        after_graph = _snapshot(graph)
        entry = {
            "change": "reclassify",
            "reason": reason,
            "diff": diff(before_graph, after_graph, reason=reason, origin="structure_revision"),
        }
        self.entries.append(entry)
        return node

    def _record(self, change: str, before: dict, after: dict, reason: str) -> None:
        self.entries.append({"change": change, "reason": reason, "before": before, "after": copy.deepcopy(after)})


def _snapshot(graph: KnowledgeGraph) -> KnowledgeGraph:
    clone = KnowledgeGraph(max_nodes=graph.max_nodes, max_edges=graph.max_edges)
    for node_id, node in graph.nodes.items():
        payload = {key: value for key, value in node.items() if key != "node_id"}
        clone.add_node(node_id, **payload)
    for edge_id, edge in graph.edges.items():
        payload = {key: value for key, value in edge.items() if key not in {"edge_id", "source", "predicate", "target"}}
        clone.add_edge(edge_id, edge["source"], edge["predicate"], edge["target"], **payload)
    return clone

"""In-memory graph. Nodes are retired, not deleted."""

from __future__ import annotations

import json
from pathlib import Path

from ultra_manager.perception.records import GraphError


FORMAT_VERSION = 1


class KnowledgeGraph:
    def __init__(self, *, max_nodes: int = 1000, max_edges: int = 2000) -> None:
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.nodes: dict[str, dict] = {}
        self.edges: dict[str, dict] = {}

    def add_node(self, node_id: str, **payload) -> dict:
        if node_id in self.nodes:
            raise GraphError("graph", f"duplicate node {node_id}")
        if len(self.nodes) >= self.max_nodes:
            raise GraphError("graph", "node limit reached")
        record = {"node_id": node_id, "retired": False, **payload}
        self.nodes[node_id] = record
        return record

    def add_edge(self, edge_id: str, source: str, predicate: str, target: str, **payload) -> dict:
        if edge_id in self.edges:
            raise GraphError("graph", f"duplicate edge {edge_id}")
        if len(self.edges) >= self.max_edges:
            raise GraphError("graph", "edge limit reached")
        record = {
            "edge_id": edge_id,
            "source": source,
            "predicate": predicate,
            "target": target,
            "causal_claim": False,
            **payload,
        }
        self.edges[edge_id] = record
        return record

    def retire(self, node_id: str, reason: str) -> dict:
        node = self.nodes[node_id]
        node["retired"] = True
        node["retire_reason"] = reason
        return node

    def find_nodes(self, **query) -> list[dict]:
        return [node for node in self.nodes.values() if _match(node, query)]

    def find_edges(self, **query) -> list[dict]:
        return [edge for edge in self.edges.values() if _match(edge, query)]

    def subgraph(self, node_ids: set[str]) -> dict:
        nodes = {key: value for key, value in self.nodes.items() if key in node_ids}
        edges = {
            key: value
            for key, value in self.edges.items()
            if value["source"] in node_ids and value["target"] in node_ids
        }
        return {"nodes": nodes, "edges": edges}

    def duplicate_candidates(self) -> list[dict]:
        groups: dict[tuple, list[str]] = {}
        for node in self.nodes.values():
            key = (node.get("normalized_name"), node.get("entity_type"))
            groups.setdefault(key, []).append(node["node_id"])
        return [{"key": key, "node_ids": ids} for key, ids in groups.items() if key[0] and len(ids) > 1]

    def to_dict(self) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "nodes": [self.nodes[key] for key in sorted(self.nodes)],
            "edges": [self.edges[key] for key in sorted(self.edges)],
        }

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path, *, max_nodes: int = 1000, max_edges: int = 2000) -> "KnowledgeGraph":
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if document.get("format_version") != FORMAT_VERSION:
            raise GraphError("graph", "unsupported graph version")
        graph = cls(max_nodes=max_nodes, max_edges=max_edges)
        for node in document.get("nodes", []):
            node_id = node["node_id"]
            payload = {key: value for key, value in node.items() if key != "node_id"}
            graph.add_node(node_id, **payload)
        for edge in document.get("edges", []):
            edge_id = edge["edge_id"]
            payload = {key: value for key, value in edge.items() if key not in {"edge_id", "source", "predicate", "target"}}
            graph.add_edge(edge_id, edge["source"], edge["predicate"], edge["target"], **payload)
        return graph


def diff(
    before: KnowledgeGraph,
    after: KnowledgeGraph,
    *,
    reason: str | None = None,
    origin: str | None = None,
) -> dict:
    before_nodes, after_nodes = set(before.nodes), set(after.nodes)
    before_edges, after_edges = set(before.edges), set(after.edges)
    changed = [
        node_id
        for node_id in before_nodes & after_nodes
        if before.nodes[node_id] != after.nodes[node_id]
    ]
    return {
        "added_nodes": sorted(after_nodes - before_nodes),
        "removed_nodes": sorted(before_nodes - after_nodes),
        "changed_nodes": sorted(changed),
        "added_edges": sorted(after_edges - before_edges),
        "removed_edges": sorted(before_edges - after_edges),
        "reason": reason,
        "origin": origin,
    }


def _match(record: dict, query: dict) -> bool:
    return all(record.get(key) == value for key, value in query.items())

"""Reliability checks. Conflicts stay in the graph and are marked unresolved."""

from __future__ import annotations

from ultra_manager.perception.structure.knowledge_graph import KnowledgeGraph


def reliability_problems(graph: KnowledgeGraph) -> list[dict]:
    problems = []
    seen_nodes: set[str] = set()
    for key, node in graph.nodes.items():
        if key in seen_nodes or key != node.get("node_id"):
            problems.append({"category": "Duplicate ID", "node_id": key})
        seen_nodes.add(key)
        if not node.get("source_id"):
            problems.append({"category": "Provenance Missing", "node_id": key})
    seen_edges: set[str] = set()
    linked: set[str] = set()
    for key, edge in graph.edges.items():
        if key in seen_edges or key != edge.get("edge_id"):
            problems.append({"category": "Duplicate ID", "edge_id": key})
        seen_edges.add(key)
        linked.add(edge["source"])
        linked.add(edge["target"])
        if edge["source"] not in graph.nodes or edge["target"] not in graph.nodes:
            problems.append({
                "category": "Dangling Reference",
                "edge_id": key,
                "source": edge["source"],
                "target": edge["target"],
            })
        else:
            for endpoint in (edge["source"], edge["target"]):
                if graph.nodes[endpoint].get("retired") is True:
                    problems.append({"category": "Retired Node Reference", "edge_id": key, "node_id": endpoint})
            source = graph.nodes.get(edge["source"])
            if source is not None and edge.get("subject_name") not in (None, source.get("normalized_name")):
                problems.append({"category": "Invalid Relation Direction", "edge_id": key})
        if not edge.get("source_id"):
            problems.append({"category": "Provenance Missing", "edge_id": key})
    for node_id in graph.nodes:
        if node_id not in linked:
            problems.append({"category": "Isolated Node", "node_id": node_id})
    for cycle in _cycles(graph):
        problems.append({"category": "Cyclic Reference", "node_ids": cycle})
    return problems


def contradiction_records(bundle: dict) -> list[dict]:
    found = []
    grouped: dict[tuple, list] = {}
    for item in bundle.get("attributes", []):
        if item.get("polarity") != "positive":
            continue
        grouped.setdefault((item.get("subject"), item.get("name")), []).append(item)
    for key, items in grouped.items():
        signatures = {(item.get("value"), item.get("unit")) for item in items}
        if len(signatures) > 1:
            found.append({
                "category": "Contradictory Attributes",
                "subject": key[0],
                "name": key[1],
                "values": sorted(map(str, signatures)),
                "resolution_state": "unresolved",
                "kept": True,
            })
    return found


def _cycles(graph: KnowledgeGraph) -> list[list[str]]:
    adjacency: dict[str, list[str]] = {}
    for edge in graph.edges.values():
        adjacency.setdefault(edge["source"], []).append(edge["target"])
    found: list[list[str]] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def walk(node: str, stack: list[str]) -> None:
        if node in visiting:
            if node in stack:
                found.append(stack[stack.index(node):] + [node])
            return
        if node in visited:
            return
        visiting.add(node)
        for nxt in adjacency.get(node, []):
            walk(nxt, stack + [node])
        visiting.remove(node)
        visited.add(node)

    for node_id in graph.nodes:
        walk(node_id, [])
    return found

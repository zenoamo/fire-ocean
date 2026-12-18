"""Read-only checks on a ``RelationGraph``.

Adding these checks does not change ``RelationGraph.add``.
Observed edges and inferred edges stay distinct.  Repeated
``add`` calls of the same observation increase the log length
and do not increase the unique-edge count.
"""

from __future__ import annotations

from collections import defaultdict

from .graph import RelationGraph, Triple


def summarize_graph(graph: RelationGraph) -> dict:
    unique = len(graph)
    log_entries = len(graph.observations)
    observed = 0
    inferred = 0
    for triple in graph.stored():
        if triple.inferred:
            inferred += 1
        else:
            observed += 1
    cycles = inferred_cycles(graph)
    return {
        "unique_edges": unique,
        "observation_log_entries": log_entries,
        "duplicate_log_entries": log_entries - unique,
        "observed_edges": observed,
        "inferred_edges": inferred,
        "inferred_cycle_count": len(cycles),
        "self_support_count": len(self_supporting(graph)),
        "causal_claim": False,
    }


def inferred_cycles(graph: RelationGraph) -> tuple[tuple[str, ...], ...]:
    """Cycles that use only inferred edges.  Observed facts are not walked."""
    nxt: dict[str, list[str]] = defaultdict(list)
    for triple in graph.stored():
        if triple.inferred:
            nxt[triple.subject].append(triple.obj)
    white, gray, black = 0, 1, 2
    color: dict[str, int] = {}
    cycles: list[tuple[str, ...]] = []

    def walk(node: str, stack: list[str]) -> None:
        color[node] = gray
        stack.append(node)
        for child in nxt.get(node, []):
            state = color.get(child, white)
            if state == gray:
                begin = stack.index(child)
                cycles.append(tuple(stack[begin:] + [child]))
            elif state == white:
                walk(child, stack)
        stack.pop()
        color[node] = black

    for node in sorted(nxt):
        if color.get(node, white) == white:
            walk(node, [])
    return tuple(cycles)


def self_supporting(graph: RelationGraph) -> tuple[Triple, ...]:
    """Inferred edges that appear on a path of inferred edges back to themselves."""
    found = []
    for triple in graph.stored():
        if not triple.inferred:
            continue
        if _reaches(graph, triple.obj, triple.subject, seen=set()):
            found.append(triple)
    return tuple(found)


def _reaches(graph: RelationGraph, start: str, goal: str,
             seen: set[str]) -> bool:
    if start == goal:
        return True
    if start in seen:
        return False
    seen.add(start)
    for triple in graph.outgoing(start):
        if triple.inferred and _reaches(graph, triple.obj, goal, seen):
            return True
    return False


def inferences_using(graph: RelationGraph, subject: str,
                     relation: str, obj: str) -> tuple[Triple, ...]:
    """Inferred edges whose backward path contains this edge.

    The matched edge itself is included when it is inferred.
    Removing it from belief is a caller decision; this function
    does not delete.
    """
    hit = []
    for triple in graph.stored():
        if not triple.inferred:
            continue
        explanation = graph.backward_paths(triple.obj, observed_only=False)
        for path in explanation.paths:
            if any(item.subject == subject and item.relation == relation
                   and item.obj == obj for item in path):
                hit.append(triple)
                break
    return tuple(hit)

"""Unknown structures become candidates. Nothing here promotes them."""

from __future__ import annotations

from ultra_manager.perception.learning.attribute_structure import structure_key, structure_record
from ultra_manager.perception.records import stable_id
from ultra_manager.perception.structure.knowledge_graph import KnowledgeGraph


class ConceptLedger:
    def __init__(self) -> None:
        self.candidates: dict[str, dict] = {}
        self.history: list[dict] = []

    def observe(self, graph: KnowledgeGraph, attributes: list[dict] | None = None) -> list[dict]:
        created = []
        for node in graph.nodes.values():
            if node.get("entity_type") != "unknown":
                continue
            candidate = self._ensure(node["normalized_name"], "unclassified entity")
            _remember(candidate, node["node_id"])
            created.append(candidate)
        if attributes is None:
            groups: dict[str, list[str]] = {}
            for node in graph.nodes.values():
                for attribute in node.get("attribute_names", []):
                    groups.setdefault(attribute, []).append(node["node_id"])
            for name, members in groups.items():
                if len(set(members)) >= 2:
                    created.append(self._ensure(f"shared:{name}", "shared attribute pattern"))
            return created
        created.extend(self._from_attributes(graph, attributes))
        return created

    def merge_candidate(self, left: str, right: str) -> dict:
        item = self._ensure(f"merge:{left}:{right}", "merge candidate")
        item["status"] = "candidate"
        item["members"] = [left, right]
        return item

    def split_candidate(self, name: str, reason: str) -> dict:
        item = self._ensure(f"split:{name}", "split candidate")
        item["reason"] = reason
        return item

    def promote(self, candidate_id: str, *, human_confirmed: bool, reviewer: str) -> dict:
        item = self.candidates[candidate_id]
        if human_confirmed is not True or not reviewer.strip():
            item["status"] = "candidate"
            return item
        before = item["status"]
        item["status"] = "promoted"
        item["reviewer"] = reviewer
        self.history.append({"candidate_id": candidate_id, "before": before, "after": "promoted", "reason": "human confirmation"})
        return item

    def _from_attributes(self, graph: KnowledgeGraph, attributes: list[dict]) -> list[dict]:
        by_name: dict[str, list[str]] = {}
        for node in graph.nodes.values():
            by_name.setdefault(node.get("normalized_name"), []).append(node["node_id"])
        rows: dict[str, list[dict]] = {node["node_id"]: [] for node in graph.nodes.values()}
        for attribute in attributes:
            for node_id in by_name.get(attribute.get("subject"), []):
                rows[node_id].append(attribute)
        created = []
        grouped: dict[tuple, list[str]] = {}
        for node_id, owned in rows.items():
            if not owned:
                continue
            grouped.setdefault(structure_key(owned), []).append(node_id)
        for key, members in grouped.items():
            unique = sorted(set(members))
            if not key or len(unique) < 2:
                continue
            item = self._ensure(f"structure:{key}", "shared attribute structure")
            if item["status"] == "candidate":
                item["basis"] = "attribute_structure"
                item["entity_ids"] = unique
                item["structure"] = structure_record(rows[unique[0]])
                item["values_used"] = False
                item["reason"] = "shared attribute structure"
            created.append(item)
        for coincidence in _value_coincidences(rows):
            item = self._ensure(f"value:{coincidence['value']}", "value coincidence")
            if item["status"] == "candidate":
                item["basis"] = "value_coincidence"
                item["entity_ids"] = coincidence["entity_ids"]
                item["values_used"] = True
                item["structure"] = None
                item["reason"] = "equal values are not a shared attribute structure"
            created.append(item)
        return created

    def _ensure(self, name: str, reason: str) -> dict:
        candidate_id = stable_id("concept", name)
        if candidate_id in self.candidates:
            return self.candidates[candidate_id]
        item = {
            "candidate_id": candidate_id,
            "name": name,
            "status": "candidate",
            "reason": reason,
            "entity_ids": [],
            "basis": reason,
            "values_used": False,
        }
        self.candidates[candidate_id] = item
        return item


def _remember(candidate: dict, node_id: str) -> None:
    if node_id not in candidate["entity_ids"]:
        candidate["entity_ids"].append(node_id)


def _value_coincidences(rows: dict[str, list[dict]]) -> list[dict]:
    buckets: dict[object, list[tuple]] = {}
    for node_id, owned in rows.items():
        if not owned:
            continue
        key = structure_key(owned)
        for item in owned:
            if item.get("value") is None:
                continue
            buckets.setdefault(item["value"], []).append((node_id, key))
    found = []
    for value, items in buckets.items():
        identifiers = sorted({item[0] for item in items})
        structures = {item[1] for item in items}
        if len(identifiers) >= 2 and len(structures) >= 2:
            found.append({"value": value, "entity_ids": identifiers})
    return found

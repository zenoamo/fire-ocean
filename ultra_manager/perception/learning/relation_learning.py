"""Remember predicates that the rules proposed. Memory is not correctness."""

from __future__ import annotations


class RelationMemory:
    def __init__(self) -> None:
        self.predicates: dict[str, dict] = {}

    def observe(self, relations: list[dict]) -> list[dict]:
        stored = []
        for relation in relations:
            name = relation["predicate"]
            slot = self.predicates.setdefault(name, {"predicate": name, "count": 0, "status": "candidate"})
            slot["count"] += 1
            stored.append(slot)
        return stored

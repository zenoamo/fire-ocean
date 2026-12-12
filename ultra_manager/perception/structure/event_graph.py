"""Events and temporal links. A precedes-edge is not a cause."""

from __future__ import annotations

from ultra_manager.perception.records import GraphError


class EventGraph:
    def __init__(self) -> None:
        self.events: dict[str, dict] = {}
        self.links: list[dict] = []

    def add_event(self, event: dict) -> dict:
        event_id = event["event_id"]
        if event_id in self.events:
            raise GraphError("event_graph", f"duplicate event {event_id}")
        stored = dict(event)
        stored["causal_claim"] = False
        self.events[event_id] = stored
        return stored

    def add_precedence(self, earlier_id: str, later_id: str) -> dict:
        if earlier_id not in self.events or later_id not in self.events:
            raise GraphError("event_graph", "precedence requires both events")
        link = {
            "earlier": earlier_id,
            "later": later_id,
            "relation": "temporally_precedes",
            "causal_claim": False,
        }
        self.links.append(link)
        return link

    def to_dict(self) -> dict:
        return {
            "format_version": 1,
            "events": [self.events[key] for key in sorted(self.events)],
            "links": list(self.links),
        }

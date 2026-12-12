"""Events. temporal order is not marked as a cause."""

from ultra_manager.perception.representation.text_rules import extract_document


def extract_events(sentences, source_id: str) -> list[dict]:
    return extract_document(sentences, source_id)["events"]

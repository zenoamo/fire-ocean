"""Directed relations. Unclear predicates stay as candidates or are omitted."""

from ultra_manager.perception.representation.text_rules import extract_document


def extract_relations(sentences, source_id: str) -> list[dict]:
    return extract_document(sentences, source_id)["relations"]

"""Absolute times, relative offsets, and inferred times stay distinct."""

from ultra_manager.perception.representation.text_rules import extract_document


def extract_temporals(sentences, source_id: str) -> list[dict]:
    return extract_document(sentences, source_id)["temporals"]

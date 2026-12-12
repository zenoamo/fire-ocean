"""Attribute records. A number is not the same object as its unit."""

from ultra_manager.perception.representation.text_rules import extract_document


def extract_attributes(sentences, source_id: str) -> list[dict]:
    return extract_document(sentences, source_id)["attributes"]

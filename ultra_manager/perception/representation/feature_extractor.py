"""Symbolic features. No embedding model is loaded."""

from __future__ import annotations

from ultra_manager.perception.records import SourceDocument


def extract_features(document: SourceDocument, sentences: list) -> dict:
    paragraphs = [part for part in document.normalized_content.split("\n\n") if part]
    return {
        "kind": "symbolic",
        "embedding_model": None,
        "sentence_count": len(sentences),
        "paragraph_count": len(paragraphs),
        "character_count": len(document.normalized_content),
        "sentences": [span.to_dict() for span in sentences],
    }

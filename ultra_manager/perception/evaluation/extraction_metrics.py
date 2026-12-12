"""Scores against a labeled split. Empty labels produce no accuracy claim."""

from __future__ import annotations


def score_documents(cases: list[dict], predictions: list[dict]) -> dict:
    if not cases:
        return _empty("no evaluation cases")
    buckets = {
        "entity": [_tally(case.get("entities", []), _entity_keys(pred)) for case, pred in zip(cases, predictions)],
        "attribute": [_tally(case.get("attributes", []), _attribute_keys(pred)) for case, pred in zip(cases, predictions)],
        "relation": [_tally(case.get("relations", []), _relation_keys(pred)) for case, pred in zip(cases, predictions)],
        "temporal": [_tally(case.get("temporals", []), _temporal_keys(pred)) for case, pred in zip(cases, predictions)],
    }
    entity = _micro(buckets["entity"])
    relation = _micro(buckets["relation"])
    temporal = _micro(buckets["temporal"])
    exact = sum(1 for item in buckets["entity"] if item["exact"]) / len(cases)
    ambiguous = [case for case in cases if case.get("expect_uncertainty") == "AMBIGUOUS"]
    unknown_hits = 0
    for case, pred in zip(cases, predictions):
        if case.get("expect_uncertainty") != "AMBIGUOUS":
            continue
        senses = [item for item in pred["entities"] if item["uncertainty"] == "AMBIGUOUS"]
        if len(senses) >= 2 and all(item["uncertainty"] != "CONFIRMED" for item in pred["entities"]):
            unknown_hits += 1
    unknown = None if not ambiguous else unknown_hits / len(ambiguous)
    return {
        "precision": entity["precision"],
        "recall": entity["recall"],
        "f1": entity["f1"],
        "exact_match": exact,
        "entity_resolution_accuracy": entity["recall"],
        "relation_extraction_accuracy": relation["f1"],
        "temporal_extraction_accuracy": temporal["f1"],
        "attribute_f1": _micro(buckets["attribute"])["f1"],
        "unknown_detection": unknown,
        "support": {name: _micro(rows) for name, rows in buckets.items()},
        "note": "synthetic key overlap; not a real-world accuracy",
    }


def _entity_keys(pred: dict) -> set[tuple]:
    return {(item["normalized_name"], item["entity_type"]) for item in pred["entities"]}


def _attribute_keys(pred: dict) -> set[tuple]:
    return {
        (item["subject"], item["name"], item["value"], item.get("unit"), item["polarity"])
        for item in pred["attributes"]
    }


def _relation_keys(pred: dict) -> set[tuple]:
    return {(item["subject"], item["predicate"], item["object"], item["polarity"]) for item in pred["relations"]}


def _temporal_keys(pred: dict) -> set[tuple]:
    return {
        (item["kind"], item["value"])
        for item in pred["temporals"]
        if item.get("observed") is True and item.get("value") is not None and item["kind"] != "inferred"
    }


def _gold_set(rows: list[dict], kind: str) -> set[tuple]:
    if kind == "entity":
        return {(row["normalized_name"], row["entity_type"]) for row in rows}
    if kind == "attribute":
        return {(row["subject"], row["name"], row["value"], row.get("unit"), row["polarity"]) for row in rows}
    if kind == "relation":
        return {(row["subject"], row["predicate"], row["object"], row["polarity"]) for row in rows}
    return {(row["kind"], row["value"]) for row in rows}


def _tally(gold_rows: list[dict], predicted: set[tuple]) -> dict:
    kind = "entity"
    if gold_rows and "predicate" in gold_rows[0]:
        kind = "relation"
    elif gold_rows and "polarity" in gold_rows[0] and "subject" in gold_rows[0] and "name" in gold_rows[0]:
        kind = "attribute"
    elif gold_rows and "kind" in gold_rows[0] and "entity_type" not in gold_rows[0]:
        kind = "temporal"
    elif predicted and len(next(iter(predicted))) == 2 and gold_rows and "entity_type" not in gold_rows[0] and "kind" in gold_rows[0]:
        kind = "temporal"
    gold = _gold_set(gold_rows, _infer_kind(gold_rows, predicted))
    tp = gold & predicted
    return {
        "tp": len(tp),
        "fp": len(predicted - gold),
        "fn": len(gold - predicted),
        "exact": gold == predicted,
    }


def _infer_kind(gold_rows: list[dict], predicted: set[tuple]) -> str:
    if gold_rows and "entity_type" in gold_rows[0]:
        return "entity"
    if gold_rows and "predicate" in gold_rows[0]:
        return "relation"
    if gold_rows and "name" in gold_rows[0]:
        return "attribute"
    if gold_rows and "kind" in gold_rows[0]:
        return "temporal"
    if predicted and len(next(iter(predicted))) == 4:
        sample = next(iter(predicted))
        if sample[1] in {"temperature", "mass", "length", "pressure", "speed"}:
            return "attribute"
        return "relation"
    return "temporal" if predicted and not gold_rows else "entity"


def _micro(rows: list[dict]) -> dict:
    tp = sum(item["tp"] for item in rows)
    fp = sum(item["fp"] for item in rows)
    fn = sum(item["fn"] for item in rows)
    precision = None if tp + fp == 0 else tp / (tp + fp)
    recall = None if tp + fn == 0 else tp / (tp + fn)
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _empty(note: str) -> dict:
    return {
        "precision": None,
        "recall": None,
        "f1": None,
        "exact_match": None,
        "entity_resolution_accuracy": None,
        "relation_extraction_accuracy": None,
        "temporal_extraction_accuracy": None,
        "attribute_f1": None,
        "unknown_detection": None,
        "note": note,
    }

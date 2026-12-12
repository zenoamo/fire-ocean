"""Phase-2 error records. A missing gold label stays a miss."""

from __future__ import annotations

from ultra_manager.perception.records import stable_id


_SEVERITY = {
    "Entity Miss": "high",
    "Entity False Positive": "medium",
    "Attribute Miss": "high",
    "Attribute Mismatch": "high",
    "Relation Direction Error": "high",
    "Relation Hallucination": "high",
    "Temporal Error": "high",
    "Ambiguity Collapse": "high",
    "Negation Error": "high",
    "Unsupported Causal Claim": "high",
    "Provenance Missing": "high",
    "Unknown Misclassification": "medium",
}


def classify_case(case: dict, prediction: dict) -> list[dict]:
    found = []
    doc_id = case.get("id", "")
    gold_entities = {(row["normalized_name"], row["entity_type"]) for row in case.get("entities", [])}
    pred_entities = {(row["normalized_name"], row["entity_type"]) for row in prediction.get("entities", [])}
    for name, kind in sorted(gold_entities - pred_entities):
        found.append(_record(doc_id, "Entity Miss", {"name": name, "entity_type": kind}, None, prediction, f"{name} / {kind} は予測に無い"))
    for name, kind in sorted(pred_entities - gold_entities):
        found.append(_record(doc_id, "Entity False Positive", None, {"name": name, "entity_type": kind}, prediction, f"{name} / {kind} は正解に無い"))
    gold_attributes = _attribute_set(case.get("attributes", []))
    pred_attributes = _attribute_set(prediction.get("attributes", []))
    for item in sorted(gold_attributes - pred_attributes):
        same_slot = [row for row in pred_attributes if row[0] == item[0] and row[1] == item[1]]
        category = "Attribute Mismatch" if same_slot else "Attribute Miss"
        found.append(_record(doc_id, category, _attribute_dict(item), [ _attribute_dict(row) for row in same_slot ], prediction, "属性の正解と予測が一致しない"))
    for item in sorted(pred_attributes - gold_attributes):
        if any(row[0] == item[0] and row[1] == item[1] for row in gold_attributes):
            continue
        found.append(_record(doc_id, "Attribute Mismatch", None, _attribute_dict(item), prediction, "正解に無い属性が付いている"))
    for gold in case.get("attributes", []):
        if gold.get("polarity") != "negative":
            continue
        invented = [
            row for row in prediction.get("attributes", [])
            if row.get("subject") == gold.get("subject")
            and row.get("name") == gold.get("name")
            and row.get("value") == gold.get("value")
            and row.get("polarity") == "positive"
        ]
        if invented:
            found.append(_record(doc_id, "Negation Error", gold, invented, prediction, "否定の属性が肯定として出ている"))
    gold_relations = {(row["subject"], row["predicate"], row["object"]) for row in case.get("relations", [])}
    pred_relations = {(row["subject"], row["predicate"], row["object"]) for row in prediction.get("relations", [])}
    for subject, predicate, obj in sorted(pred_relations - gold_relations):
        if (obj, predicate, subject) in gold_relations:
            category = "Relation Direction Error"
            explanation = "関係の向きが逆である"
        else:
            category = "Relation Hallucination"
            explanation = "正解に無い関係が出ている"
        found.append(_record(doc_id, category, None, {"subject": subject, "predicate": predicate, "object": obj}, prediction, explanation))
    gold_time = {(row["kind"], row["value"]) for row in case.get("temporals", [])}
    pred_time = {
        (row["kind"], row["value"])
        for row in prediction.get("temporals", [])
        if row.get("observed") is True and row.get("value") is not None and row.get("kind") != "inferred"
    }
    if gold_time != pred_time and (gold_time or pred_time):
        found.append(_record(doc_id, "Temporal Error", sorted(map(list, gold_time)), sorted(map(list, pred_time)), prediction, "観測された時刻が一致しない"))
    if case.get("expect_uncertainty") == "AMBIGUOUS":
        senses = [row for row in prediction.get("entities", []) if row.get("uncertainty") == "AMBIGUOUS"]
        names = {row["normalized_name"] for row in senses}
        gold_names = {row["normalized_name"] for row in case.get("entities", [])}
        if len(senses) < 2 or not gold_names <= names:
            found.append(_record(doc_id, "Ambiguity Collapse", sorted(gold_names), sorted(names), prediction, "複数の解釈が一つに潰れている"))
    if case.get("expect_uncertainty") == "UNKNOWN" or case.get("expect_unknown_predicate"):
        unknown_items = [
            row for row in prediction.get("entities", []) + prediction.get("temporals", []) + prediction.get("relations", [])
            if row.get("uncertainty") == "UNKNOWN"
        ]
        confirmed = any(
            row.get("uncertainty") == "CONFIRMED"
            for row in prediction.get("entities", []) + prediction.get("attributes", []) + prediction.get("relations", [])
        )
        if confirmed or not unknown_items:
            found.append(_record(doc_id, "Unknown Misclassification", "UNKNOWN", [row.get("uncertainty") for row in prediction.get("entities", [])], prediction, "未知のまま残っていない"))
    for hypothesis in prediction.get("hypotheses", []):
        unsupported = hypothesis.get("causal_claim") is True or (
            hypothesis.get("validation_status") == "experimentally_supported" and not hypothesis.get("experiment_ids")
        )
        if unsupported:
            found.append(_record(doc_id, "Unsupported Causal Claim", False, hypothesis.get("validation_status"), prediction, "時間的前後または未検証の仮説が因果として出ている"))
    for collection in ("entities", "attributes", "relations", "temporals"):
        for item in prediction.get(collection, []):
            source = (item.get("provenance") or {}).get("source_id")
            if not source:
                found.append(_record(doc_id, "Provenance Missing", case.get("id"), item.get("entity_id") or item.get("attribute_id") or item.get("relation_id") or item.get("temporal_id"), prediction, f"{collection} に source_id が無い"))
    return found


def _attribute_set(rows: list[dict]) -> set[tuple]:
    return {
        (row.get("subject"), row.get("name"), row.get("value"), row.get("unit"), row.get("polarity"))
        for row in rows
    }


def _attribute_dict(item: tuple) -> dict:
    subject, name, value, unit, polarity = item
    return {"subject": subject, "name": name, "value": value, "unit": unit, "polarity": polarity}


def _record(doc_id: str, category: str, expected, actual, prediction: dict, explanation: str) -> dict:
    names = set()
    if isinstance(expected, dict) and expected.get("name"):
        names.add(expected["name"])
    if isinstance(expected, dict) and expected.get("normalized_name"):
        names.add(expected["normalized_name"])
    node_ids = [
        node["node_id"]
        for node in (prediction.get("graph") or {}).get("nodes", [])
        if node.get("normalized_name") in names
    ]
    edge_ids = [
        edge["edge_id"]
        for edge in (prediction.get("graph") or {}).get("edges", [])
        if edge.get("predicate") and isinstance(actual, dict) and edge.get("predicate") == actual.get("predicate")
    ]
    return {
        "error_id": stable_id("err", doc_id, category, expected, actual),
        "source_document_id": doc_id,
        "expected": expected,
        "actual": actual,
        "error_category": category,
        "severity": _SEVERITY[category],
        "affected_node_ids": node_ids,
        "affected_edge_ids": edge_ids,
        "explanation": explanation,
    }

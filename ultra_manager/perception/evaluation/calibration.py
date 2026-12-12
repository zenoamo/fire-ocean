"""Calibration is unavailable until a separate calibration split exists."""

from __future__ import annotations


def expected_calibration_error(rows: list[dict], *, split: str) -> dict:
    if split != "calibration":
        return {
            "value": None,
            "kind": "unavailable",
            "note": "refusing to report calibration on a split other than calibration",
        }
    if len(rows) < 8:
        return {"value": None, "kind": "unavailable", "note": "not enough calibration rows"}
    total = 0.0
    weight = 0
    for row in rows:
        total += abs(float(row["confidence"]) - float(row["accuracy"])) * int(row["count"])
        weight += int(row["count"])
    if weight == 0:
        return {"value": None, "kind": "unavailable", "note": "empty calibration counts"}
    return {
        "value": total / weight,
        "kind": "derived",
        "derivation": "weighted absolute gap between confidence and accuracy",
        "note": "this is only defined for an explicit calibration split",
    }


def calibration_report(
    rows: list[dict],
    *,
    split: str,
    slot: str,
    dataset_id: str,
    method: str,
    version: str,
) -> dict:
    """Derived gap statistics. The input scores stay uncalibrated rule strengths."""
    report = {
        "slot": slot,
        "split": split,
        "dataset_id": dataset_id,
        "method": method,
        "version": version,
        "calibrated": False,
        "probability_interpretation": False,
        "expected_calibration_error": None,
        "brier_score": None,
        "reliability_diagram": None,
        "buckets": None,
        "kind": "unavailable",
        "note": "rule strengths are not probabilities; no calibrator was fit",
    }
    selected = [row for row in rows if row.get("slot") == slot]
    if split != "calibration" or len(selected) < 8:
        return report
    diagram = []
    edges = (0.0, 0.25, 0.5, 0.75, 1.0)
    brier_total = 0.0
    ece_total = 0.0
    for left, right in zip(edges, edges[1:]):
        if right == 1.0:
            bucket = [row for row in selected if left <= float(row["confidence"]) <= right]
        else:
            bucket = [row for row in selected if left <= float(row["confidence"]) < right]
        count = len(bucket)
        if count == 0:
            diagram.append({
                "low": left,
                "high": right,
                "count": 0,
                "mean_confidence": None,
                "accuracy": None,
            })
            continue
        mean_confidence = sum(float(row["confidence"]) for row in bucket) / count
        accuracy = sum(float(row["correct"]) for row in bucket) / count
        ece_total += abs(mean_confidence - accuracy) * count
        diagram.append({
            "low": left,
            "high": right,
            "count": count,
            "mean_confidence": mean_confidence,
            "accuracy": accuracy,
        })
    for row in selected:
        gap = float(row["confidence"]) - float(row["correct"])
        brier_total += gap * gap
    report["expected_calibration_error"] = ece_total / len(selected)
    report["brier_score"] = brier_total / len(selected)
    report["reliability_diagram"] = diagram
    report["buckets"] = diagram
    report["kind"] = "derived"
    report["note"] = "derived from hand-labeled calibration rows; scores were not turned into probabilities"
    return report

"""Sensor tables. An outlier candidate is not a confirmed anomaly."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from ultra_manager.perception.ingestion.base import read_bounded
from ultra_manager.perception.records import PerceptionError, SourceDocument, stable_id


def load_sensor_file(path: Path, *, max_bytes: int) -> SourceDocument:
    raw = read_bounded(path, max_bytes=max_bytes)
    text = raw.decode("utf-8")
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        rows = _from_json(text)
        source_type = "sensor_json"
    elif suffix == ".csv":
        rows = _from_csv(text)
        source_type = "sensor_csv"
    else:
        raise PerceptionError("ingestion", "sensor file must be .csv or .json")
    series = analyze_series(rows)
    return SourceDocument(
        data_id=stable_id("sensor", path.name, len(rows)),
        source_type=source_type,
        source_id=Path(path).name,
        raw_reference=str(path),
        normalized_content=json.dumps(series["points"], ensure_ascii=False),
        timestamp=series["points"][0]["timestamp"] if series["points"] else None,
        metadata=series,
        original_text=text,
    )


def analyze_series(rows: list[dict]) -> dict:
    points = []
    missing = []
    for index, row in enumerate(rows):
        timestamp = row.get("timestamp")
        unit = row.get("unit")
        raw_value = row.get("value")
        if timestamp in (None, "") or raw_value in (None, ""):
            missing.append({"index": index, "timestamp": timestamp, "value": raw_value})
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            missing.append({"index": index, "timestamp": timestamp, "value": raw_value, "reason": "not a number"})
            continue
        points.append({"timestamp": str(timestamp), "value": value, "unit": None if unit in (None, "") else str(unit)})
    values = [point["value"] for point in points]
    flags = _outlier_candidates(values)
    for point, flag in zip(points, flags):
        point["outlier_candidate"] = flag
        point["confirmed_anomaly"] = False
    units = sorted({point["unit"] for point in points if point["unit"]})
    return {
        "points": points,
        "missing": missing,
        "units": units,
        "count": len(points),
        "missing_count": len(missing),
        "note": "outlier_candidate is a robust-scale flag, not a confirmed anomaly",
    }


def _outlier_candidates(values: list[float]) -> list[bool]:
    if len(values) < 3:
        return [False for _ in values]
    median = statistics.median(values)
    deviations = [abs(value - median) for value in values]
    mad = statistics.median(deviations)
    if mad == 0:
        return [value != median for value in values]
    scale = 1.4826 * mad
    return [abs(value - median) / scale > 3 for value in values]


def _from_csv(text: str) -> list[dict]:
    return list(csv.DictReader(text.splitlines()))


def _from_json(text: str) -> list[dict]:
    payload = json.loads(text)
    if isinstance(payload, dict):
        payload = payload.get("rows", [])
    if not isinstance(payload, list):
        raise PerceptionError("ingestion", "sensor json must be a list")
    return payload

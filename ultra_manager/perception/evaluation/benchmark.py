"""Run the labeled synthetic set. Development cases are not the reported score."""

from __future__ import annotations

import json
import time
from pathlib import Path

from ultra_manager.perception.evaluation.error_analysis import analyze
from ultra_manager.perception.evaluation.extraction_metrics import score_documents
from ultra_manager.perception.limits import configuration_hash, load_default


def run_benchmark(orchestrator, path: Path) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("split") != "eval":
        raise ValueError("the reported benchmark accepts the eval split only")
    started = time.perf_counter()
    predictions = []
    errors = []
    for case in document["cases"]:
        result = orchestrator.run_text(case["text"], source_id=case["id"])
        prediction = result.to_dict()
        predictions.append(prediction)
        errors.extend(analyze(case, prediction))
    elapsed = time.perf_counter() - started
    limits = load_default()
    return {
        "dataset_version": document["dataset_version"],
        "split": "eval",
        "configuration_hash": configuration_hash(limits),
        "extraction_method": limits["extraction_method"],
        "metrics": score_documents(document["cases"], predictions),
        "processing_time_s": {"value": elapsed, "kind": "measured", "unit": "seconds"},
        "memory_usage": predictions[-1]["memory_usage"] if predictions else {"value": None, "kind": "unavailable"},
        "error_categories": errors,
        "scope": "controlled synthetic sentences written for these rules; not a general-world accuracy",
    }

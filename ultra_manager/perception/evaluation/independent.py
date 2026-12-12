"""Run a held-out split without treating train or dev as the reported score."""

from __future__ import annotations

from pathlib import Path

from ultra_manager.perception.evaluation.datasets import datasets_in, find_leakage, load_dataset
from ultra_manager.perception.evaluation.error_analysis.classify import classify_case
from ultra_manager.perception.evaluation.reliability import extended_metrics
from ultra_manager.perception.limits import configuration_hash, load_default
from ultra_manager.perception.records import EXTRACTION_METHOD, EXTRACTION_VERSION, stable_id


def evaluate_path(orchestrator, path: Path, *, require_eval: bool = True) -> dict:
    document = load_dataset(path)
    return evaluate_document(orchestrator, document, require_eval=require_eval, dataset_dir=Path(path).parent)


def evaluate_document(orchestrator, document: dict, *, require_eval: bool = True, dataset_dir: Path | None = None) -> dict:
    if require_eval and document.get("split") != "eval":
        raise ValueError("held-out evaluation accepts the eval split only")
    leakage = []
    if dataset_dir is not None and dataset_dir.is_dir():
        siblings = [item for item in datasets_in(dataset_dir) if item.get("dataset_id") == document.get("dataset_id")]
        leakage = find_leakage(siblings)
    limits = load_default()
    config_hash = configuration_hash(limits)
    scored_cases = []
    predictions = []
    failures = []
    errors = []
    for case in document["cases"]:
        result = orchestrator.run_text(case["text"], source_id=case["id"]).to_dict()
        if case.get("expect_failure") or case.get("score") is False or document.get("split") == "stress":
            failures.append({"id": case["id"], "ok": result["ok"], "failed_step": result["failed_step"], "error": result["error"]})
            continue
        scored_cases.append(case)
        predictions.append(result)
        errors.extend(classify_case(case, result))
    if leakage:
        metrics = _unavailable("split leakage detected; refusing an accuracy claim")
    elif not scored_cases:
        metrics = _unavailable("no scored cases; this split is not an accuracy claim")
    else:
        metrics = extended_metrics(scored_cases, predictions)
    run_id = stable_id("run", document.get("content_hash"), config_hash, EXTRACTION_METHOD, EXTRACTION_VERSION, document.get("split"))
    return {
        "evaluation_run_id": run_id,
        "dataset_id": document.get("dataset_id"),
        "version": document.get("version"),
        "split": document.get("split"),
        "source": document.get("source"),
        "annotation_schema_version": document.get("annotation_schema_version"),
        "annotation_status": document.get("annotation_status"),
        "content_hash": document.get("content_hash"),
        "configuration_hash": config_hash,
        "extraction_method": EXTRACTION_METHOD,
        "extraction_version": EXTRACTION_VERSION,
        "held_out": document.get("split") == "eval" and not leakage,
        "rules_adjusted_on_this_split": False,
        "leakage": leakage,
        "metrics": metrics,
        "errors": errors,
        "unscored": failures,
        "scope": "controlled synthetic generalization set; not a general-world accuracy",
    }


def _unavailable(note: str) -> dict:
    return {
        "precision": None,
        "recall": None,
        "f1": None,
        "exact_match": None,
        "entity_f1": None,
        "attribute_f1": None,
        "relation_f1": None,
        "temporal_f1": None,
        "unknown_detection": None,
        "ambiguity_detection": None,
        "unsupported_claim_rate": None,
        "contradiction_detection": None,
        "note": note,
    }

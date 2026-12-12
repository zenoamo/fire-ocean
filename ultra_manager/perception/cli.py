"""Perception commands. Held-out evaluation accepts the eval split only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultra_manager.perception.evaluation.benchmark import run_benchmark
from ultra_manager.perception.evaluation.calibration import calibration_report
from ultra_manager.perception.evaluation.datasets import datasets_in, find_leakage, load_dataset, validate_dataset
from ultra_manager.perception.evaluation.error_analysis.report import write_error_report
from ultra_manager.perception.evaluation.independent import evaluate_path
from ultra_manager.perception.evaluation.performance import measure_pipeline
from ultra_manager.perception.limits import load_default
from ultra_manager.perception.pipeline.orchestrator import PerceptionOrchestrator
from ultra_manager.perception.records import EXTRACTION_METHOD, EXTRACTION_VERSION
from ultra_manager.perception.structure.knowledge_graph import KnowledgeGraph
from ultra_manager.perception.structure.structure_validator import validate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="upl")
    sub = parser.add_subparsers(dest="command", required=True)

    validate_cmd = sub.add_parser("dataset")
    validate_sub = validate_cmd.add_subparsers(dest="dataset_command", required=True)
    dataset_validate = validate_sub.add_parser("validate")
    dataset_validate.add_argument("path", type=Path)
    dataset_inspect = validate_sub.add_parser("inspect")
    dataset_inspect.add_argument("path", type=Path)

    evaluate_cmd = sub.add_parser("evaluate")
    evaluate_cmd.add_argument("path", type=Path)
    evaluate_cmd.add_argument("--report-dir", type=Path, default=None)

    errors_cmd = sub.add_parser("analyze-errors")
    errors_cmd.add_argument("path", type=Path)
    errors_cmd.add_argument("--report-dir", type=Path, required=True)

    benchmark_cmd = sub.add_parser("benchmark")
    benchmark_cmd.add_argument("--dataset", type=Path, default=None)
    benchmark_cmd.add_argument("--repeats", type=int, default=5)
    benchmark_cmd.add_argument("--text", default="大阪は都市である。")

    graph_cmd = sub.add_parser("graph")
    graph_sub = graph_cmd.add_subparsers(dest="graph_command", required=True)
    graph_validate = graph_sub.add_parser("validate")
    graph_validate.add_argument("path", type=Path)

    report_cmd = sub.add_parser("report")
    report_cmd.add_argument("path", type=Path)
    report_cmd.add_argument("--report-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "dataset" and args.dataset_command == "validate":
        return _dataset_validate(args.path)
    if args.command == "dataset" and args.dataset_command == "inspect":
        return _dataset_inspect(args.path)
    if args.command == "evaluate":
        return _evaluate(args.path, args.report_dir)
    if args.command == "analyze-errors":
        return _evaluate(args.path, args.report_dir)
    if args.command == "benchmark":
        return _benchmark(args.dataset, args.repeats, args.text)
    if args.command == "graph" and args.graph_command == "validate":
        return _graph_validate(args.path)
    if args.command == "report":
        return _report(args.path, args.report_dir)
    return 2


def _dataset_validate(path: Path) -> int:
    folder = path if path.is_dir() else path.parent
    documents = datasets_in(folder) if path.is_dir() else [load_dataset(path)]
    errors = []
    for document in documents:
        errors.extend(validate_dataset(document))
    leakage = find_leakage(documents)
    payload = {"ok": not errors and not leakage, "errors": errors, "leakage": leakage}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["ok"] else 2


def _dataset_inspect(path: Path) -> int:
    document = load_dataset(path)
    print(json.dumps({
        "dataset_id": document["dataset_id"],
        "version": document["version"],
        "split": document["split"],
        "source": document["source"],
        "annotation_schema_version": document["annotation_schema_version"],
        "annotation_status": document["annotation_status"],
        "content_hash": document["content_hash"],
        "cases": len(document["cases"]),
    }, ensure_ascii=False, indent=2))
    return 0


def _evaluate(path: Path, report_dir: Path | None) -> int:
    report = evaluate_path(PerceptionOrchestrator(), path, require_eval=True)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if report_dir is not None:
        write_error_report(report, report_dir)
    return 0 if not report["leakage"] else 2


def _benchmark(dataset: Path | None, repeats: int, text: str) -> int:
    orchestrator = PerceptionOrchestrator()
    measured = measure_pipeline(orchestrator, [text], repeats=repeats)
    payload = {"performance": measured}
    if dataset is not None:
        payload["synthetic_benchmark"] = run_benchmark(orchestrator, dataset)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if measured.get("ok") else 2


def _graph_validate(path: Path) -> int:
    graph = KnowledgeGraph.load(path)
    result = validate(graph, {"attributes": [], "relations": [], "hypotheses": []})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 2


def _report(path: Path, report_dir: Path) -> int:
    from ultra_manager.perception.limits import configuration_hash

    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("split") == "calibration":
        slots = [
            calibration_report(
                document.get("rows", []),
                split=document["split"],
                slot=slot,
                dataset_id=document["dataset_id"],
                method=EXTRACTION_METHOD,
                version=EXTRACTION_VERSION,
            )
            for slot in ("extraction_confidence", "grounding_confidence", "relation_confidence", "temporal_confidence")
        ]
        written = write_error_report({
            "evaluation_run_id": document["content_hash"][:16],
            "dataset_id": document["dataset_id"],
            "split": "calibration",
            "version": document["version"],
            "content_hash": document["content_hash"],
            "configuration_hash": configuration_hash(load_default()),
            "extraction_method": EXTRACTION_METHOD,
            "extraction_version": EXTRACTION_VERSION,
            "held_out": False,
            "metrics": {"note": "calibration rows are not an extraction accuracy"},
            "errors": [],
            "scope": "calibration fixture; scores are not probabilities",
            "calibration": slots,
        }, report_dir)
        print(json.dumps({"written": written, "calibrated": False}, ensure_ascii=False, indent=2))
        return 0
    report = evaluate_path(PerceptionOrchestrator(), path, require_eval=True)
    written = write_error_report(report, report_dir)
    print(json.dumps({"written": written, "evaluation_run_id": report["evaluation_run_id"]}, ensure_ascii=False))
    return 0

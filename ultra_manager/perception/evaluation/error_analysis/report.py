"""Markdown and JSON reports for one evaluation run."""

from __future__ import annotations

import json
from pathlib import Path


def write_error_report(report: dict, directory: Path) -> dict:
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    stem = report.get("evaluation_run_id", "report")
    json_path = folder / f"{stem}.json"
    markdown_path = folder / f"{stem}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(markdown_path)}


def _markdown(report: dict) -> str:
    metrics = report.get("metrics") or {}
    lines = [
        f"# {report.get('dataset_id', 'perception')} {report.get('split', '')}",
        "",
        f"- evaluation_run_id: `{report.get('evaluation_run_id')}`",
        f"- dataset version: `{report.get('version')}`",
        f"- content_hash: `{report.get('content_hash')}`",
        f"- configuration_hash: `{report.get('configuration_hash')}`",
        f"- extraction: `{report.get('extraction_method')}` {report.get('extraction_version')}",
        f"- held_out: {report.get('held_out')}",
        "",
        "## Metrics",
        "",
    ]
    for key in (
        "precision",
        "recall",
        "f1",
        "exact_match",
        "entity_f1",
        "attribute_f1",
        "relation_f1",
        "temporal_f1",
        "unknown_detection",
        "ambiguity_detection",
        "unsupported_claim_rate",
        "contradiction_detection",
    ):
        lines.append(f"- {key}: {metrics.get(key)}")
    lines.extend(["", report.get("scope", ""), "", "## Errors", ""])
    errors = report.get("errors") or []
    if not errors:
        lines.append("誤りレコードは 0 件。")
    for error in errors:
        lines.append(
            f"- `{error.get('error_id')}` {error.get('error_category')} "
            f"({error.get('severity')}) {error.get('source_document_id')}: {error.get('explanation')}"
        )
    lines.append("")
    return "\n".join(lines)

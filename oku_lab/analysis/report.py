"""Write analysis JSON, CSV, and Markdown beside a measurement record.

The measurement file is not opened for writing.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from oku_lab.analysis.scaling import analyze_experiment
from oku_lab.core.experiment import export_json


def analysis_paths(directory: Path, experiment_id: str) -> dict[str, Path]:
    stem = f"{experiment_id}.analysis"
    return {
        "json": directory / f"{stem}.json",
        "csv": directory / f"{stem}.csv",
        "markdown": directory / f"{stem}.md",
    }


def write_reports(record: dict, directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    analysis = analyze_experiment(record)
    experiment_id = str(record.get("experiment_id") or "experiment")
    paths = analysis_paths(directory, experiment_id)
    export_json(analysis, paths["json"])
    _write_csv(analysis, paths["csv"])
    paths["markdown"].write_text(_markdown(record, analysis), encoding="utf-8")
    return paths


def _write_csv(analysis: dict, path: Path) -> None:
    fieldnames = (
        "row_type",
        "experiment_id",
        "coupling_mode",
        "n_per_block",
        "steps",
        "repeats",
        "warmup_runs",
        "metric",
        "value",
        "kind",
        "note",
    )
    experiment_id = analysis.get("source_experiment_id")
    rows = []
    for coupling, series in (analysis.get("performance_scaling") or {}).get("by_coupling", {}).items():
        for point in series.get("points") or []:
            for metric in (
                "forward_time_s",
                "reverse_time_s",
                "forward_steps_per_second",
                "initialization_time_s",
                "peak_rss_bytes",
                "estimated_peak_bytes",
                "tape_bits",
                "bits_per_node_per_step",
                "bits_per_block_node_per_step",
            ):
                body = point[metric]
                rows.append(
                    {
                        "row_type": "scaling_point",
                        "experiment_id": experiment_id,
                        "coupling_mode": coupling,
                        "n_per_block": point.get("n_per_block"),
                        "steps": point.get("steps"),
                        "repeats": point.get("repeats"),
                        "warmup_runs": point.get("warmup_runs"),
                        "metric": metric,
                        "value": "" if body.get("value") is None else body.get("value"),
                        "kind": body.get("kind"),
                        "note": body.get("derivation") or body.get("note") or "",
                    }
                )
    for group in (analysis.get("scaling_efficiency") or {}).get("groups") or []:
        condition = group.get("condition") or {}
        for pair in group.get("pairs") or []:
            linear = pair["time"]["forward_time_s"]["linear_scaling_ratio"]
            rows.append(
                {
                    "row_type": "efficiency",
                    "experiment_id": experiment_id,
                    "coupling_mode": condition.get("coupling_mode"),
                    "n_per_block": pair.get("n_per_block"),
                    "steps": condition.get("steps"),
                    "repeats": condition.get("repeats"),
                    "warmup_runs": condition.get("warmup_runs"),
                    "metric": "forward_linear_scaling_ratio",
                    "value": "" if linear.get("value") is None else linear.get("value"),
                    "kind": linear.get("kind"),
                    "note": linear.get("derivation") or "",
                }
            )
    for item in (analysis.get("scaling_efficiency") or {}).get("excluded") or []:
        rows.append(
            {
                "row_type": "excluded",
                "experiment_id": experiment_id,
                "coupling_mode": item.get("coupling_mode"),
                "n_per_block": item.get("n_per_block"),
                "steps": item.get("steps"),
                "repeats": item.get("repeats"),
                "warmup_runs": item.get("warmup_runs"),
                "metric": "",
                "value": "",
                "kind": "",
                "note": item.get("reason") or "",
            }
        )
    for warning in analysis.get("warnings") or []:
        rows.append(
            {
                "row_type": "warning",
                "experiment_id": experiment_id,
                "coupling_mode": warning.get("coupling_mode"),
                "n_per_block": warning.get("n_per_block"),
                "steps": "",
                "repeats": "",
                "warmup_runs": "",
                "metric": warning.get("code"),
                "value": "",
                "kind": "",
                "note": warning.get("message") or "",
            }
        )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _num(body: dict | None) -> str:
    if not isinstance(body, dict) or body.get("value") is None:
        return "—"
    value = body["value"]
    kind = body.get("kind") or ""
    if isinstance(value, float):
        rendered = f"{value:.6g}"
    else:
        rendered = str(value)
    return f"{rendered}（{kind}）"


def _markdown(record: dict, analysis: dict) -> str:
    source = analysis["source"]
    counts = analysis["counts"]
    maximum = analysis["max_completed_n_per_block"]
    lines = [
        "# OKU 分析レポート",
        "",
        "このファイルは測定レコードの分析です。元の JSON / CSV は変更していません。",
        "",
        "## 実験",
        "",
        f"- 実験 ID: `{source.get('experiment_id')}`",
        f"- 開始: {source.get('started_at')}",
        f"- 終了: {source.get('finished_at')}",
        f"- プロファイル: {source.get('profile_name')}",
        f"- プロファイル sha256: `{source.get('profile_sha256')}`",
        "",
        "## 実行環境",
        "",
        f"- Python: {source.get('python_version')}",
        f"- NumPy: {source.get('numpy_version')}",
        f"- OS: {source.get('operating_system')}",
        f"- CPU: {source.get('cpu_model')}",
        f"- バックエンド: {source.get('compute_backend')}",
        f"- GPU 検出名: {source.get('gpu_model')}",
        f"- gpu_compute_used: {source.get('gpu_compute_used')}",
        f"- git commit: `{source.get('git_commit')}`",
        f"- git dirty: {source.get('git_dirty')}",
        f"- git diff sha256: `{source.get('git_diff_sha256')}`",
        "",
        "GPU の型番は検出結果です。GPU 上の実行時間は分析していません。",
        "",
        "## 測定条件",
        "",
        "比較に使う条件は coupling、steps、repeats、warmup_runs、seed、input_dim、fan_in、reservoir パラメータ、バックエンドです。どれかが違うケースの所要時間比は出していません。",
        "",
        "## 件数",
        "",
        f"- ケース: {counts.get('cases')}",
        f"- 完了: {counts.get('completed')}",
        f"- 中止: {counts.get('aborted')}",
        f"- エラー: {counts.get('error')}",
        f"- 完了した最大 n_per_block: {maximum.get('any')}",
        f"- dense の完了最大: {maximum.get('dense')}",
        f"- sparse の完了最大: {maximum.get('sparse')}",
        "",
        "## 性能の一覧",
        "",
        "ノード数ごとの値です。steps や repeats が揃っていない列は、一つの制御された曲線ではありません。",
        "",
    ]
    for coupling, series in (analysis.get("performance_scaling") or {}).get("by_coupling", {}).items():
        uniform = "条件は揃っています" if series.get("conditions_uniform") else "条件は揃っていません"
        lines.append(f"### {coupling}（{uniform}）")
        lines.append("")
        lines.append("| n/block | steps | repeats | forward s | reverse s | steps/s | init s | peak RSS | estimated peak |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for point in series.get("points") or []:
            lines.append(
                "| {n} | {steps} | {repeats} | {forward} | {reverse} | {sps} | {init} | {rss} | {est} |".format(
                    n=point.get("n_per_block"),
                    steps=point.get("steps"),
                    repeats=point.get("repeats"),
                    forward=_num(point.get("forward_time_s")),
                    reverse=_num(point.get("reverse_time_s")),
                    sps=_num(point.get("forward_steps_per_second")),
                    init=_num(point.get("initialization_time_s")),
                    rss=_num(point.get("peak_rss_bytes")),
                    est=_num(point.get("estimated_peak_bytes")),
                )
            )
        lines.append("")
    lines.extend(
        [
            "## スケーリング効率",
            "",
            "基準は、同じ条件グループの最小 n_per_block です。linear_scaling_ratio は time_ratio / node_ratio で、1 はノード数に比例して時間が伸びたことを示す記述です。計算量の証明ではありません。",
            "",
        ]
    )
    groups = (analysis.get("scaling_efficiency") or {}).get("groups") or []
    if not groups:
        lines.append("条件の揃った複数ノードのグループはありません。")
        lines.append("")
    for group in groups:
        condition = group.get("condition") or {}
        lines.append(
            f"- {condition.get('coupling_mode')} steps={condition.get('steps')} "
            f"repeats={condition.get('repeats')} warmup={condition.get('warmup_runs')} "
            f"基準 n={group.get('n_ref')}"
        )
        for pair in group.get("pairs") or []:
            linear = pair["time"]["forward_time_s"]["linear_scaling_ratio"]
            lines.append(
                f"  - n={pair.get('n_per_block')} forward linear_scaling_ratio={_num(linear)}"
            )
    lines.extend(["", "## 比較から外したもの", ""])
    excluded = (analysis.get("scaling_efficiency") or {}).get("excluded") or []
    if not excluded:
        lines.append("除外はありません。")
    else:
        for item in excluded:
            lines.append(
                f"- {item.get('coupling_mode')} n={item.get('n_per_block')} "
                f"status={item.get('status')}: {item.get('reason')}"
            )
    lines.extend(["", "## Dense と Sparse", ""])
    comparisons = (analysis.get("dense_sparse") or {}).get("comparisons") or []
    if not comparisons:
        lines.append("同じ条件で両方の結合を測ったノードはありません。")
    for row in comparisons:
        lines.append(
            f"- n={row.get('n_per_block')} steps={row.get('steps')} repeats={row.get('repeats')} "
            f"forward dense/sparse={_num(row.get('forward_time_ratio_dense_over_sparse'))}"
        )
    unmatched = (analysis.get("dense_sparse") or {}).get("unmatched") or []
    for item in unmatched:
        lines.append(f"- n={item.get('n_per_block')} 比較せず: {item.get('reason')}")
    lines.extend(
        [
            "",
            "## メモリ",
            "",
            "peak RSS はサンプルした実測です。estimated peak は実行前モデルです。二つの数値を同じ使用量としては読んでいません。",
            "",
            "## テープ",
            "",
            "`bits_per_node_per_step` の分母は `2 * n_per_block` です。`bits_per_block_node_per_step` の分母は `n_per_block` です。",
            "",
        ]
    )
    for group in (analysis.get("tape_scaling") or {}).get("groups") or []:
        condition = group.get("condition") or {}
        lines.append(
            f"- {condition.get('coupling_mode')} steps={condition.get('steps')} repeats={condition.get('repeats')}"
        )
        for point in group.get("points") or []:
            lines.append(
                f"  - n={point.get('n_per_block')} bits={_num(point.get('tape_bits'))} "
                f"per_node={_num(point.get('bits_per_node_per_step'))} "
                f"per_block_node={_num(point.get('bits_per_block_node_per_step'))}"
            )
    reversal = analysis.get("exact_reversal") or {}
    lines.extend(
        [
            "",
            "## Exact reversal",
            "",
            f"- 完了ケース: {reversal.get('completed')}",
            f"- passed が true: {reversal.get('passed')}",
            f"- passed が true でない完了ケース: {reversal.get('failed')}",
            f"- 中止のため判定していないケース: {reversal.get('aborted_not_scored')}",
            "",
            "passed は、要求した繰り返しのすべてが bit 一致したときだけ true です。中止ケースは成功にしていません。",
            "",
            "## 統計上の注意",
            "",
        ]
    )
    for warning in analysis.get("warnings") or []:
        where = ""
        if warning.get("n_per_block") is not None:
            where = f" ({warning.get('coupling_mode')} n={warning.get('n_per_block')})"
        lines.append(f"- {warning.get('message')}{where}")
    lines.extend(["", "## 比較可能性", ""])
    for note in analysis.get("comparability_notes") or []:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def load_record(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("record must be an object")
    return data

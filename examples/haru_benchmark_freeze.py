"""HARU benchmark freeze v1: one-command runner for all suites.

Frozen 2026-12-14.  No sealed content is used anywhere here.

Suites (each routed end-to-end through ``TieredRouter`` with
the labelled ``StubLLM`` simulation -- no real model call):

- ``case72``     72 invented labeled cases
                 (examples/haru_false_reject_eval.py)
- ``domain80``   80 invented unknown-domain cases
                 (examples/haru_domain_eval.py)
- ``prose50``    50 hand-labeled livedoor sentences
                 (examples/haru_prose_eval.py)
- ``metaphor60`` 30 markerless-metaphor + 30 literal copula
                 cases extracted from
                 tests/test_haru_metaphor_suspect.py (the
                 test file holds 40 literal cases; the frozen
                 suite uses the first 30 for a balanced 60,
                 the remaining 10 stay unit-test-only)
- ``tiered200``  mixed 20-sentence corpus x10
                 (examples/haru_tiered_demo.py)
- ``combined202`` prose50 + case72 + domain80 through one
                 router, in that order

Metric basis: for case72/domain80/prose50/metaphor60/
combined202 a "positive" is *admitted as fact* (gate PASS
with every claim asserted) versus the hand label
should-pass-as-fact.  For tiered200 a positive is *admitted
at tier 1* (fact or stored-nonfact) versus the corpus's
expected admit/escalate/block category, plus exact routing
accuracy.  Fast-path coverage / escalation / human rates and
per-reason escalation counts come from the router decisions.

Usage:
    python examples/haru_benchmark_freeze.py            # table + JSON
    python examples/haru_benchmark_freeze.py --json     # JSON only
    python examples/haru_benchmark_freeze.py --gate     # regression gate
    python examples/haru_benchmark_freeze.py --output results.json

The gate compares against benchmarks/haru-freeze-v1/
manifest.json thresholds and exits nonzero on regression
(false positives above the frozen maximum, or precision /
recall / routing accuracy below the frozen minimum).
``--write-manifest`` deliberately re-freezes (new hashes and
thresholds); it is not part of the gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from fire_ocean.haru_router import StubLLM, TieredRouter  # noqa: E402
from fire_ocean.haru_trace import Tracer  # noqa: E402
from haru_domain_eval import CASES as DOMAIN_CASES  # noqa: E402
from haru_false_reject_eval import CASES as CASE72_CASES  # noqa: E402
from haru_prose_eval import CASES as PROSE_CASES  # noqa: E402
from haru_tiered_demo import MIXED_CORPUS  # noqa: E402

FROZEN_DATE = "2026-12-14"
MANIFEST_PATH = ROOT / "benchmarks" / "haru-freeze-v1" / "manifest.json"

# Extracted from tests/test_haru_metaphor_suspect.py
# (METAPHOR 30 + first 30 of LITERAL 40; "。" appended, as in
# that file's analyze() calls).
METAPHOR_CASES = (
    "時間は金だ", "人生は旅だ", "心は海だ", "愛は炎だ",
    "言葉は刃だ", "沈黙は金だ", "希望は光だ", "夢は翼だ",
    "記憶は宝だ", "運命は糸だ", "自由は翼だ", "孤独は氷だ",
    "怒りは火だ", "悲しみは雨だ", "知識は武器だ", "経験は宝だ",
    "歴史は鏡だ", "未来は扉だ", "音楽は薬だ", "笑顔は太陽だ",
    "声は楽器だ", "視線は矢だ", "勇気は盾だ", "信頼は橋だ",
    "友情は宝だ", "青春は嵐だ", "死は眠りだ", "真実は光だ",
    "嘘は毒だ", "約束は鎖だ",
)
LITERAL_CASES = (
    "東京は日本の首都だ", "水は液体だ", "金は金属だ",
    "猫は動物だ", "犬は哺乳類だ", "富士山は山だ",
    "太平洋は海だ", "太陽は恒星だ", "月は衛星だ",
    "地球は惑星だ", "鉄は金属だ", "氷は固体だ", "雪は結晶だ",
    "雨は降水だ", "車は乗り物だ", "飛行機は航空機だ",
    "田中さんは医師だ", "佐藤さんは教師だ", "この建物は学校だ",
    "あの店は本屋だ", "日本は島国だ", "北海道は島だ",
    "桜は花だ", "松は木だ", "鯛は魚だ", "鷹は鳥だ",
    "馬は動物だ", "塩は調味料だ", "砂糖は甘味料だ",
    "音楽は芸術だ",
)

# Files whose SHA256 the freeze manifest records: every suite
# definition, this runner + gate, and the HARU source the
# router path exercises.
HASHED_FILES = (
    "examples/haru_false_reject_eval.py",
    "examples/haru_domain_eval.py",
    "examples/haru_prose_eval.py",
    "examples/haru_tiered_demo.py",
    "tests/test_haru_metaphor_suspect.py",
    "examples/haru_benchmark_freeze.py",
    "examples/haru_benchmark_gate.py",
    "fire_ocean/haru_router.py",
    "fire_ocean/haru_trace.py",
    "fire_ocean/haru_language.py",
    "fire_ocean/haru_independent.py",
    "fire_ocean/haru_gate.py",
    "fire_ocean/haru_types.py",
    "fire_ocean/haru_memory.py",
    "fire_ocean/haru_structure.py",
    "fire_ocean/haru_provenance.py",
    "fire_ocean/haru_reason.py",
)


def _fact_cases() -> dict[str, list[tuple[str, bool, str]]]:
    """(text, should_pass_as_fact, category) per fact suite."""
    return {
        "case72": [(t, s, c) for c, t, s in CASE72_CASES],
        "domain80": [(t, s, f"{d}/{c}")
                     for d, c, t, s in DOMAIN_CASES],
        "prose50": [(t, s, c) for _id, c, t, s in PROSE_CASES],
        "metaphor60": (
            [(t + "。", False, "metaphor")
             for t in METAPHOR_CASES]
            + [(t + "。", True, "literal")
               for t in LITERAL_CASES]),
    }


def _run_router(cases: list[tuple[str, bool, str]],
                basis: str) -> dict:
    """Route every case through one fresh TieredRouter."""
    router = TieredRouter(llm=StubLLM(), tracer=Tracer(dsn=""))
    tp = fp = fn = tn = 0
    gates: Counter = Counter()
    tiers: Counter = Counter()
    for text, should, _category in cases:
        d = router.route(text)
        gates[d.haru_gate] += 1
        tiers[d.tier] += 1
        if basis == "tier1_admit":
            predicted = d.tier == "haru" and d.outcome == "admit"
        else:  # admitted as fact: PASS, every claim asserted
            predicted = (
                d.tier == "haru" and d.outcome == "admit"
                and bool(d.claim_kinds)
                and all(k == "asserted" for k in d.claim_kinds))
        tp += predicted and should
        fp += predicted and not should
        fn += not predicted and should
        tn += not predicted and not should
    summary = router.metrics.summary()
    n = len(cases)
    return {
        "n": n,
        "basis": basis,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(tp / (tp + fp), 6) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 6) if tp + fn else 0.0,
        "false_pass_rate": round(fp / (fp + tn), 6)
        if fp + tn else 0.0,
        "fast_path_coverage": summary["fast_path_coverage"],
        "escalation_rate": summary["escalation_rate"],
        "human_queue_rate": summary["human_queue_rate"],
        "escalation_by_reason": summary["escalation_by_reason"],
        "human_by_reason": summary["human_by_reason"],
        "gate_counts": dict(sorted(gates.items())),
        "tier_counts": dict(sorted(tiers.items())),
        "mean_haru_latency_ms": summary["mean_haru_latency_ms"],
        "llm_calls_stub": summary["llm_calls"],
    }


def run_all() -> dict:
    """Run every frozen suite; return the results dict."""
    fact = _fact_cases()
    suites: dict[str, dict] = {}
    for name in ("case72", "domain80", "prose50", "metaphor60"):
        suites[name] = _run_router(fact[name], "fact")

    # tiered200: expected admit vs escalate/block, x10.
    tiered_cases = [
        (text, expected == "admit", expected)
        for _ in range(10) for text, expected in MIXED_CORPUS]
    tiered = _run_router(tiered_cases, "tier1_admit")
    # Exact routing accuracy needs the expected category, so
    # recompute it in a second fresh-router pass (deterministic
    # apart from latency, which is not frozen).
    router = TieredRouter(llm=StubLLM(), tracer=Tracer(dsn=""))
    correct = 0
    for _ in range(10):
        for text, expected in MIXED_CORPUS:
            d = router.route(text)
            got = ("escalate" if d.tier in ("llm", "human")
                   else d.outcome)
            correct += got == expected
    tiered["routing_accuracy"] = round(correct / 200, 6)
    suites["tiered200"] = tiered

    combined = (fact["prose50"] + fact["case72"]
                + fact["domain80"])
    suites["combined202"] = _run_router(combined, "fact")

    return {
        "freeze": "haru-freeze-v1",
        "frozen_date": FROZEN_DATE,
        "llm": "StubLLM (simulated, labelled; no real model)",
        "sealed_content_used": False,
        "suites": suites,
    }


def format_table(results: dict) -> str:
    lines = [
        f"HARU benchmark freeze v1 ({results['frozen_date']})"
        f"  LLM: {results['llm']}",
        f"{'suite':<14}{'n':>5}{'TP':>5}{'FP':>5}{'FN':>5}"
        f"{'TN':>5}{'prec':>8}{'recall':>8}{'fast':>8}"
        f"{'esc':>8}{'human':>8}",
    ]
    for name, s in results["suites"].items():
        lines.append(
            f"{name:<14}{s['n']:>5}{s['tp']:>5}{s['fp']:>5}"
            f"{s['fn']:>5}{s['tn']:>5}{s['precision']:>8.3f}"
            f"{s['recall']:>8.3f}"
            f"{s['fast_path_coverage']:>8.3f}"
            f"{s['escalation_rate']:>8.3f}"
            f"{s['human_queue_rate']:>8.3f}")
        if "routing_accuracy" in s:
            lines.append(
                f"{'':<14}routing_accuracy="
                f"{s['routing_accuracy']:.3f}")
        if s["escalation_by_reason"]:
            reasons = ", ".join(
                f"{k}={v}" for k, v in
                s["escalation_by_reason"].items())
            lines.append(f"{'':<14}escalation_by_reason: {reasons}")
    return "\n".join(lines)


def file_hashes() -> dict[str, str]:
    return {
        rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        for rel in HASHED_FILES
    }


def build_manifest(results: dict) -> dict:
    thresholds = {}
    for name, s in results["suites"].items():
        entry = {
            "fp_max": s["fp"],
            "precision_min": s["precision"],
            "recall_min": s["recall"],
        }
        if "routing_accuracy" in s:
            entry["routing_accuracy_min"] = s["routing_accuracy"]
        thresholds[name] = entry
    return {
        "freeze": "haru-freeze-v1",
        "frozen_date": FROZEN_DATE,
        "llm": results["llm"],
        "sealed_content_used": False,
        "notes": (
            "Self-made / hand-labeled suites; see "
            "docs/haru-benchmark-freeze.md for honest limits. "
            "Latency is measured per run and deliberately not "
            "frozen. metaphor60 = 30 metaphor + first 30 of "
            "the 40 literal cases in "
            "tests/test_haru_metaphor_suspect.py."),
        "suite_sizes": {
            name: s["n"] for name, s in results["suites"].items()},
        "thresholds": thresholds,
        "frozen_results": {
            name: {k: v for k, v in s.items()
                   if k != "mean_haru_latency_ms"}
            for name, s in results["suites"].items()},
        "sha256": file_hashes(),
    }


def check_gate(results: dict, manifest: dict,
               strict_hashes: bool = False) -> list[str]:
    """Return regression messages; empty means the gate passes."""
    problems: list[str] = []
    for name, entry in manifest["thresholds"].items():
        s = results["suites"].get(name)
        if s is None:
            problems.append(f"{name}: suite missing from results")
            continue
        if s["fp"] > entry["fp_max"]:
            problems.append(
                f"{name}: FP {s['fp']} > frozen max "
                f"{entry['fp_max']}")
        if s["precision"] < entry["precision_min"]:
            problems.append(
                f"{name}: precision {s['precision']} < frozen "
                f"min {entry['precision_min']}")
        if s["recall"] < entry["recall_min"]:
            problems.append(
                f"{name}: recall {s['recall']} < frozen min "
                f"{entry['recall_min']}")
        if "routing_accuracy_min" in entry and s.get(
                "routing_accuracy", 0.0) < entry[
                "routing_accuracy_min"]:
            problems.append(
                f"{name}: routing_accuracy "
                f"{s.get('routing_accuracy')} < frozen min "
                f"{entry['routing_accuracy_min']}")
    drift = [
        rel for rel, digest in manifest.get("sha256", {}).items()
        if file_hashes().get(rel) != digest]
    if drift:
        message = (
            "hash drift vs freeze (source changed since "
            f"{manifest.get('frozen_date')}): "
            + ", ".join(drift))
        if strict_hashes:
            problems.append(message)
        else:
            print(f"warning: {message}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true",
                        help="print JSON only (no table)")
    parser.add_argument("--output", type=Path,
                        help="also write results JSON here")
    parser.add_argument("--gate", action="store_true",
                        help="compare against the freeze manifest; "
                             "exit nonzero on regression")
    parser.add_argument("--strict-hashes", action="store_true",
                        help="with --gate, hash drift also fails")
    parser.add_argument("--manifest", type=Path,
                        default=MANIFEST_PATH)
    parser.add_argument("--write-manifest", action="store_true",
                        help="deliberately re-freeze the manifest "
                             "from current results")
    args = parser.parse_args(argv)

    results = run_all()
    if args.write_manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(build_manifest(results),
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"wrote {args.manifest}")
    if not args.json:
        print(format_table(results))
    payload = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    if args.json or not args.gate:
        print(payload)
    if args.gate:
        manifest = json.loads(
            args.manifest.read_text(encoding="utf-8"))
        problems = check_gate(results, manifest,
                              strict_hashes=args.strict_hashes)
        if problems:
            print("GATE FAIL:")
            for problem in problems:
                print(f"  - {problem}")
            return 1
        print("GATE PASS: no regression vs haru-freeze-v1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Ultra Seal demo with a synthetic dummy sealed set.

Shows: seal -> budgeted aggregate-only evaluation -> budget
exhaustion refusal -> tamper detection.  No real sealed content.

Run: python examples/ultra_seal_demo.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.ultra_seal import (
    BudgetExceeded,
    Ledger,
    ManifestMismatch,
    create_manifest,
    run_sealed_evaluation,
    verify_manifest,
)


def dummy_evaluator(sealed_dir):
    # A real evaluator would read cases here and score them.
    # It may only return aggregate numbers / short labels.
    count = len(list(Path(sealed_dir).rglob("*.txt")))
    return {"cases": count, "recovered": count - 1, "verdict": "partial"}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        sealed = tmp / "sealed"
        sealed.mkdir()
        for name in ("case_a.txt", "case_b.txt", "case_c.txt"):
            (sealed / name).write_text(f"dummy {name}\n", encoding="utf-8")
        ledger_path = tmp / "ledger.jsonl"

        manifest = create_manifest(sealed, seal_id="dummy-seal-v1")
        print("== seal ==")
        print(f"  seal_id={manifest['seal_id']} "
              f"files={manifest['file_count']} "
              f"bytes={manifest['total_bytes']}")
        print(f"  aggregate_sha256={manifest['aggregate_sha256'][:16]}...")

        print("== budgeted evaluation (budget=2) ==")
        for _ in range(2):
            result = run_sealed_evaluation(
                sealed, dummy_evaluator, manifest=manifest,
                ledger_path=ledger_path, budget=2,
                evaluator_label="dummy-eval")
            print(f"  run #{result['run_index']} "
                  f"aggregate={result['aggregate']} "
                  f"remaining={result['budget_remaining']}")
        try:
            run_sealed_evaluation(
                sealed, dummy_evaluator, manifest=manifest,
                ledger_path=ledger_path, budget=2,
                evaluator_label="dummy-eval")
        except BudgetExceeded as exc:
            print(f"  run #3 refused: {exc}")

        print("== tamper detection ==")
        (sealed / "case_a.txt").write_text("tampered\n", encoding="utf-8")
        check = verify_manifest(manifest, sealed)
        print(f"  verify ok={check['ok']} mismatched={check['mismatched']}")
        try:
            run_sealed_evaluation(
                sealed, dummy_evaluator, manifest=manifest,
                ledger_path=ledger_path, budget=10,
                evaluator_label="dummy-eval")
        except ManifestMismatch as exc:
            print(f"  evaluation refused: {exc}")

        ledger = Ledger(ledger_path)
        print("== ledger ==")
        print(f"  entries={len(ledger.entries())} "
              f"chain={ledger.verify_chain()}")


if __name__ == "__main__":
    main()

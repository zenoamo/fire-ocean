"""HARU provenance demo: dependency roots, closed gate bypass.

    Source X -> Evidence A (record 1)
             -> Evidence B (record 2)   not independent
    Source Y -> Evidence C              independent

Run: python examples/haru_provenance_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire_ocean.haru_gate import validate_verification
from fire_ocean.haru_memory import GateRefusal, HaruMemory
from fire_ocean.haru_provenance import Observation, Provenance
from fire_ocean.haru_reason import verify
from fire_ocean.haru_types import evidence_id_for


def obs(text, source=None, derived_from=()):
    return Observation(text, Provenance(
        source_id=source, derived_from=tuple(derived_from)))


def main() -> None:
    print("== X/A,B vs Y/C: roots, not record count ==")
    observations = [
        obs("扉は開いた。", "X"),          # A
        obs("朝、扉は開いた。", "X"),      # B, same source
        obs("夕方、扉は開いた。", "Y"),    # C, independent
    ]
    verdict = verify("扉は開いた。", observations)
    print(f"  3 records, roots={verdict.support_roots} "
          f"count={verdict.independent_support_count} "
          f"accepted={verdict.accepted}")

    print("== republication: Y derived from X adds no root ==")
    original = "扉は開いた。"
    observations = [
        obs(original, "X"),
        obs("朝、扉は開いた。", "Y",
            derived_from=(evidence_id_for(
                original, 0, len(original)),)),
    ]
    verdict = verify("扉は開いた。", observations)
    print(f"  roots={verdict.support_roots} "
          f"accepted={verdict.accepted} "
          f"({verdict.acceptance_reason})")

    print("== unspecified provenance: unverified, not assumed ==")
    verdict = verify("扉は開いた。",
                     ["扉は開いた。", "朝、扉は開いた。"])
    print(f"  count={verdict.independent_support_count} "
          f"accepted={verdict.accepted}")
    print(f"  gate: {validate_verification(verdict, ['扉は開いた。', '朝、扉は開いた。']).decision}")

    print("== HaruMemory.add is gated (no bypass) ==")
    memory = HaruMemory()
    memory.add("扉は開いた。", source_id="X")
    memory.add("窓は開いた。", source_id="X")
    memory.add("猫は動物だ。", source_id="Y")
    print(f"  stats={memory.stats()}")
    try:
        memory.add("彼は来るかもしれない。")
    except GateRefusal as refusal:
        print(f"  held text refused via add: "
              f"{refusal.report.decision}, "
              f"records still {memory.stats()['records']}")


if __name__ == "__main__":
    main()

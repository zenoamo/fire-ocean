"""HARU validation gate demo: PASS admission, tampered refusal.

Run: python examples/haru_gate_demo.py
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_gate import admit_to_memory, validate_verification
from fire_ocean.haru_language import analyze
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_provenance import Observation, Provenance
from fire_ocean.haru_reason import verify


def show(title, report):
    print(f"== {title} ==")
    print(f"  decision={report.decision} admitted={report.admitted} "
          f"counts={report.counts}")
    for check in report.checks:
        if check.status != "PASS":
            print(f"  {check.status:10s} {check.name}: {check.reason}")


def main():
    memory = HaruMemory()

    show("clean observation",
         admit_to_memory(memory, "猫は動物だ。"))
    show("held observation (unresolved pronoun + modality)",
         admit_to_memory(memory, "彼は来るかもしれない。"))

    # Tampered upstream object: forged evidence id.  The gate
    # recomputes it and refuses; memory is unchanged.
    text = "扉は開いた。"
    result = analyze(text)
    forged = replace(
        result,
        claims=(replace(result.claims[0],
                        evidence_id="ev:0000000000000000"),))
    show("tampered evidence id",
         admit_to_memory(memory, text, result=forged))
    print(f"  memory records: {memory.stats()['records']} "
          f"(only the clean observation entered)")

    observations = [
        Observation("扉は開いた。", Provenance(source_id="X")),
        Observation("昨日、扉は開いた。", Provenance(source_id="Y"))]
    verdict = verify("扉は開いた。", observations)
    show("accepted verdict, observations supplied",
         validate_verification(verdict, observations))
    show("accepted verdict, observations withheld",
         validate_verification(verdict))


if __name__ == "__main__":
    main()

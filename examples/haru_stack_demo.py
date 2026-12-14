"""HARU layer-stack demo (layers 1-4, new implementation).

Run: python examples/haru_stack_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire_ocean.haru_context import integrate
from fire_ocean.haru_language import analyze
from fire_ocean.haru_memory import GateRefusal, HaruMemory
from fire_ocean.haru_reason import verify
from fire_ocean.haru_structure import organize

TEXTS = [
    "猫が庭にいた。それは大きかった。",
    "扉は開いた。",
    "扉は開かなかった。",
    "天気予報によると、明日は雨だ。",
]


def main() -> None:
    print("== Layer 1: Language ==")
    result = analyze(TEXTS[0])
    for claim in result.claims:
        print(f"  {claim.kind:10} subject={claim.subject!r} "
              f"predicate={claim.predicate!r} "
              f"evidence={claim.evidence_id}")
    print(f"  causal_claim={result.causal_claim} "
          f"hypothesis_accepted={result.hypothesis_accepted}")

    print("== Layer 2: Structure ==")
    structure = organize(result)
    print(f"  entities={[e.name for e in structure.entities]}")
    for ref in structure.references:
        print(f"  unresolved {ref.surface!r} "
              f"candidates={list(ref.candidates)} resolved=False")
    print(f"  ambiguity registry: "
          f"{len(structure.ambiguity_registry)} held")

    print("== Layer 3: Context / Reasoning ==")
    context = integrate(TEXTS)
    print(f"  entities={sorted(context.entity_names)}")
    for contradiction in context.contradictions:
        print(f"  contradiction held: {contradiction.subject} / "
              f"{contradiction.content} "
              f"status={contradiction.status}")
    verdict = verify("扉は開いた。", TEXTS)
    print(f"  verify 扉は開いた -> {verdict.status} "
          f"accepted={verdict.accepted} "
          f"({verdict.acceptance_reason})")
    verdict = verify("明日は雨だ。", TEXTS)
    print(f"  verify 明日は雨だ -> {verdict.status} "
          f"(hearsay never upgraded)")

    print("== Layer 4: Memory ==")
    memory = HaruMemory()
    for text in TEXTS:
        try:
            memory.add(text)  # gated: no ungated append
        except GateRefusal as refusal:
            print(f"  refused ({refusal.report.decision}): {text}")
    memory.add(TEXTS[1])  # duplicate, detected
    print(f"  stats={memory.stats()}")
    print(f"  contradictions={len(memory.contradictions())} held")
    restored = HaruMemory.restore(memory.checkpoint())
    print(f"  checkpoint round-trip exact: "
          f"{restored.checkpoint() == memory.checkpoint()}")


if __name__ == "__main__":
    main()

"""Stage 7 demo: web knowledge cycle (simulated web, offline).

Run: python examples/stage7_demo.py

Encounter unknown terms in a text, look them up in the built-in
simulated web, extract relations into the graph, verify the concepts
in held-out context sentences, and correct the contradictions planted
in the simulated corpus (misleading single-page definitions).
Not real web browsing; see fire_ocean/web_cycle.py for honest scope.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.web_cycle import KnowledgeCycle, seed_graph

ENCOUNTER_TEXT = (
    "「リザバーコンピューティング」と「ゼロ知識証明」と「構造蒸留」と"
    " transformer について調べたい"
)

# Held-out contexts: the concepts used in different sentences than
# the pages they were learned from.
VERIFICATION_CONTEXTS = [
    "リザバーコンピューティングはニューラルネットワークの一種である。",
    "リザバーコンピューティングは時系列予測に使われる。",
    "ゼロ知識証明は暗号技術の一種である。",
    "ゼロ知識証明は認証に使われる。",
    "構造蒸留は知識抽出手法の一種である。",
    "構造蒸留は幻覚検出に使われる。",
    "A transformer is a kind of neural network.",
    "A transformer is used for translation.",
]


def main():
    cycle = KnowledgeCycle(seed_graph())
    report = cycle.run_cycle(ENCOUNTER_TEXT, VERIFICATION_CONTEXTS)

    print("== audit log ==")
    for event in cycle.audit_log:
        print(f"  [{event.step}] {event.detail}")

    print("\n== measured ==")
    print(f"  unknown terms encountered: {report.unknown_terms}")
    print(f"  terms learned: "
          f"{[r.term for r in report.learned if r.triples_added]}")
    print(f"  triples added: {report.triples_added}")
    print(f"  verification accuracy before correction: "
          f"{report.verification_before.accuracy:.3f}")
    print(f"  contradictions corrected: {len(report.corrections)}")
    for correction in report.corrections:
        print(f"    removed {correction.removed.subject} "
              f"-[{correction.removed.relation}]-> "
              f"{correction.removed.obj}; kept {correction.kept.obj}")
    print(f"  verification accuracy after correction: "
          f"{report.verification_after.accuracy:.3f}")


if __name__ == "__main__":
    main()

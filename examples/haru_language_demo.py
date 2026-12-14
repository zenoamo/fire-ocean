"""HARU language layer demo (new implementation, 2026-12-14).

Prints the structural analysis of a few invented sentences:
claim kinds, subjects, held types, and relation proposals.
Nothing here is asserted into a graph; proposals stay
PROPOSED and causation stays refused.

Run: python examples/haru_language_demo.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.haru_language import analyze

SENTENCES = [
    "猫は動物だ。",
    "扉は開かなかった。",
    "雨が降ったら、家にいる。",
    "天気予報によると、明日は雨らしい。",
    "彼は来るかもしれない。",
    "私は海に行きたい。",
    "雨が降った。だから家にいた。",
    "猫が庭にいた。それは大きかった。",
]


def main() -> None:
    for sentence in SENTENCES:
        result = analyze(sentence)
        print(sentence)
        for claim in result.claims:
            print(f"  {claim.kind:<12} subject={claim.subject!r} "
                  f"predicate={claim.predicate!r} "
                  f"object={claim.object!r} cues={list(claim.cues)}")
        for proposal in result.relation_proposals:
            print(f"  proposal     {proposal.relation} "
                  f"status={proposal.status} "
                  f"executed={proposal.executed}")
        for ref in result.unresolved_references:
            print(f"  unresolved   {ref.surface!r} "
                  f"candidates={list(ref.candidates)}")
        print(f"  contract     causal_claim={result.causal_claim} "
              f"hypothesis_accepted={result.hypothesis_accepted} "
              f"discovered_rules={list(result.discovered_rules)}")


if __name__ == "__main__":
    main()

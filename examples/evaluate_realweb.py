"""Real-web observational evaluation -- separate from fixture evaluation.

Run: python examples/evaluate_realweb.py [term ...]

Runs the Stage 7 loop against the Browser default real sources
(Wikipedia/Wikidata/Wiktionary/DuckDuckGo; Google CSE only if
configured via environment variables) and reports observational
counts only: terms processed, pages fetched, triples added and
surviving correction, contradictions flagged, source breakdown.

There is NO ground truth for real web pages, so this prints no
accuracy, no thresholds, and no verdict, and its numbers must
never be mixed into the fixture scorecards
(examples/evaluate_stage7.py, examples/evaluate_adversarial.py).
Sources cache responses outside the repository and respect
minimum request intervals; a cold-cache run takes a while.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.realweb import (format_realweb_observation,
                                run_realweb_observation)

DEFAULT_TERMS = [
    "リザバーコンピューティング",
    "ゼロ知識証明",
    "構造蒸留",
    "量子コンピュータ",
    "トランスフォーマー",
    "生成モデル",
]


def main():
    terms = sys.argv[1:] or DEFAULT_TERMS
    print(format_realweb_observation(run_realweb_observation(terms)))


if __name__ == "__main__":
    main()

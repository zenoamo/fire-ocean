"""Stage 7 evaluation scorecard (simulated fixture, offline).

Run: python examples/evaluate_stage7.py

Scores Koi's five criteria -- Knowledge Acquisition, Source
Attribution, Contradiction Detection, Knowledge Revision,
Reproducibility -- against the fixture's known ground truth.
See fire_ocean/evaluate.py for metric definitions, thresholds,
and honest caveats (tiny fixture; says nothing about real-web
extraction quality).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.evaluate import evaluate_stage7, format_scorecard


def main():
    print(format_scorecard(evaluate_stage7()))


if __name__ == "__main__":
    main()

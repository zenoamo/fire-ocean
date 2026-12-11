"""Frozen formal comparison (fixture only, offline).

Run: python examples/evaluate_comparison.py

Fire Ocean vs majority / declared-tier / reputation-only
baselines and TruthFinder / Accu (accuracy-only) truth
discovery, on the frozen scenario set, with same-input and
extra-signal methods reported separately and novel
correct-information loss measured alongside attack success.
See docs/evaluation-freeze.md.  Real-web evaluation is
separate: examples/evaluate_realweb.py.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.comparison import format_comparison, run_comparison


def main():
    print(format_comparison(run_comparison()))


if __name__ == "__main__":
    main()

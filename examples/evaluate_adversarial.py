"""Stage 7 adversarial fixture experiments (offline, ground truth known).

Run: python examples/evaluate_adversarial.py

Source poisoning, conflicting sources, temporal revision, novel
terminology (polysemy), long-run evolution, collusion
resistance against paraphrased sources, two-axis
(independence vs validity) evaluation, and executed-validity
checks against the indistinguishability boundary, and
baseline / held-out-attack comparisons, each on a
deterministic simulated fixture.  See fire_ocean/adversarial.py
for definitions and findings.  Real-web evaluation is separate:
examples/evaluate_realweb.py (observational, no ground truth).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.adversarial import format_adversarial, run_adversarial


def main():
    print(format_adversarial(run_adversarial()))


if __name__ == "__main__":
    main()

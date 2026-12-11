"""Autonomous structure discovery / transfer / self-improvement.

Partition self-discovery without a type prior, cross-domain
schema transfer with an applicability (determinism) gate,
a self-improvement loop with active observation / revision /
rollback / shift adaptation, and planning over learned
transitions.  Synthetic families only; see
fire_ocean/autonomy.py for scope.  No AGI claim.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire_ocean.autonomy import format_autonomy, run_autonomy

if __name__ == "__main__":
    print(format_autonomy(run_autonomy(seeds=5), seeds=5))

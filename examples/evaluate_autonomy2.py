"""Autonomy round 2: sparse discovery / schema choice / noisy gates.

Active sparse observation with signature-constraint partition
inference, block vs cyclic-translation vs relation-composition
schema selection across group/ring/tree families, and noisy
target gate/margin tradeoffs.  Synthetic families only; see
fire_ocean/autonomy2.py for scope.  No AGI claim.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire_ocean.autonomy2 import format_autonomy2, run_autonomy2

if __name__ == "__main__":
    print(format_autonomy2(run_autonomy2(seeds=5), seeds=5))

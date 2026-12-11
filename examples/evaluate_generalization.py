"""Generalization / transfer measurements (synthetic families).

Unseen combinations, unseen entities, unseen relation with
support examples, learning curves, prior ablations, and a
structurally different family adapted from scratch.  See
fire_ocean/generalization.py for what this does and does not
demonstrate.  No general-learning or AGI claim.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire_ocean.generalization import (format_generalization,
                                       run_generalization)

if __name__ == "__main__":
    print(format_generalization(run_generalization(seeds=5)))

"""Measure the Ultra Cinematic Pipeline on both synthetic families."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire_ocean.cinematic import (
    format_cinematic, run_cinematic_experiment)

if __name__ == "__main__":
    for family in ("group_shift", "ring"):
        print(family)
        print(format_cinematic(
            run_cinematic_experiment(seeds=20, family=family)))
        print()

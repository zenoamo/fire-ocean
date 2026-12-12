"""Reproducible measurements for the weakness-elimination round.

Does not modify frozen evaluations.  Validation seeds and test
seeds are disjoint inside ``run_weakness``.  Printed numbers are
the measurement, not a generality claim.

    python examples/evaluate_weakness.py
"""

from fire_ocean.weakness import format_weakness, run_weakness


def main() -> None:
    print(format_weakness(run_weakness()))


if __name__ == "__main__":
    main()

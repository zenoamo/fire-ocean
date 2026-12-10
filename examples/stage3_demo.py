"""Stage 3 demo: one closed autonomous cycle.

Run: python examples/stage3_demo.py
The agent predicts with zero weight updates, scores its own
uncertainty, curiosity chooses what to observe next, episodes and
concepts accumulate, and held-out accuracy is measured against
random-selection and trajectory-only baselines (5 seeds).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.cycle import run_experiment


def main():
    summary = run_experiment(seeds=range(5), budget=128,
                             checkpoints=(16, 32, 64, 128))
    print("held-out accuracy vs observations (mean +- std, 5 seeds)")
    print(f"{'condition':<24}" + "".join(
        f"{step:>14}" for step in (16, 32, 64, 128)))
    for name, values in summary.items():
        print(f"{name:<24}" + "".join(
            f"{mean:.3f}+-{std:.3f}".rjust(14)
            for mean, std in values["curve"].values()))
    print()
    print("self-model calibration at budget 128 "
          "(accuracy by uncertainty half)")
    for name, values in summary.items():
        cal = values["calibration"]
        print(f"{name:<24} low-uncertainty "
              f"{cal['low_uncertainty_accuracy'][0]:.3f}  "
              f"high-uncertainty "
              f"{cal['high_uncertainty_accuracy'][0]:.3f}")


if __name__ == "__main__":
    main()

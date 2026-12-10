"""Stage 6 demo: minimal-prior ablation.

Run: python examples/stage6_demo.py
Strips the hand-designed peer-analogy rule (and there is no 'type'
relation or supplied group structure in the Stage 3 world), leaving
trajectory matching + self-formed concepts.  Then structural
evolution (Stage 4) tries to recover the lost performance.
Selection on validation worlds only; comparison on held-out worlds.
"""

import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.evolve import AgentConfig, evaluate_config, evolve


def main():
    result = evolve(validation_seeds=(100, 101), test_seeds=range(5),
                    generations=2, population=4, budget=64,
                    predictor="minimal")
    print(f"minimal-prior validation: default "
          f"{result.default_validation_score:.3f} -> evolved "
          f"{result.best_validation_score:.3f}")
    print(f"evolved config: {asdict(result.best_config)}")
    print("held-out worlds (seeds 0-2):")
    for budget in (64, 128):
        default = evaluate_config(AgentConfig(), range(3),
                                  budget=budget, predictor="minimal")
        evolved = evaluate_config(result.best_config, range(3),
                                  budget=budget, predictor="minimal")
        print(f"  budget {budget}: minimal {default:.3f}  "
              f"minimal+evolution {evolved:.3f}")
    print("for reference, full-prior curiosity+full measured "
          "0.323 @64 / 0.972 @128 (5 seeds, Stage 3)")


if __name__ == "__main__":
    main()

"""Stage 4 demo: self-evolution of structural parameters.

Run: python examples/stage4_demo.py
Mutations are selected on validation worlds (seeds 100-101) only;
the evolved vs default comparison uses disjoint held-out worlds
(seeds 0-4) that evolution never sees.
"""

import os
import sys
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.evolve import AgentConfig, evaluate_config, evolve


def main():
    result = evolve(validation_seeds=(100, 101), test_seeds=range(5),
                    generations=3, population=5, budget=64)
    print("mutation log (validation worlds only):")
    for record in result.log:
        print(f"  gen {record.generation} "
              f"score {record.validation_score:.3f} "
              f"{'survived' if record.survived else 'rejected'} "
              f"{asdict(record.config)}")
    print(f"default validation score: "
          f"{result.default_validation_score:.3f}")
    print(f"best validation score:    "
          f"{result.best_validation_score:.3f}")
    print(f"evolved config: {asdict(result.best_config)}")
    print()
    print("held-out worlds (seeds 0-4, never used for selection):")
    for budget in (64, 128):
        default = evaluate_config(AgentConfig(), range(5),
                                  budget=budget)
        evolved = evaluate_config(result.best_config, range(5),
                                  budget=budget)
        print(f"  budget {budget}: default {default:.3f}  "
              f"evolved {evolved:.3f}")


if __name__ == "__main__":
    main()

"""Demo: episodic reversal + held-out relational prediction + explanation.

Run: python examples/demo.py
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean import FireOcean
from fire_ocean.dataset import OBJECTS, make_dataset


def main() -> None:
    type_triples, train, test = make_dataset(seed=0)
    model = FireOcean(n_per_block=128)

    # Episodic stream: observe type facts, then rewind exactly.
    initial_a = model.reservoir.a.copy()
    initial_b = model.reservoir.b.copy()
    model.observe(type_triples)
    print(f"observed {model.episodic_steps} events, "
          f"tape {model.tape_bits_per_step:.1f} bits/step")
    model.rewind()
    exact = (np.array_equal(model.reservoir.a, initial_a)
             and np.array_equal(model.reservoir.b, initial_b)
             and model.reservoir.tape_bits == 0)
    print(f"rewind to initial state bit-for-bit: {exact}")
    model.observe(type_triples)  # restore context for prediction

    # Held-out relational prediction.
    model.train_readout(train, entities=OBJECTS)
    majority = Counter(t.obj for t in test).most_common(1)[0][1] / len(test)
    print(f"train accuracy: {model.accuracy(train):.3f}")
    print(f"held-out accuracy: {model.accuracy(test):.3f} "
          f"(majority baseline ~{majority:.3f}, chance 0.125)")

    # One prediction with its graph explanation.
    example = test[0]
    predicted, _scores, explanation = model.predict(
        example.subject, example.relation)
    print(f"query ({example.subject}, {example.relation}, ?) -> "
          f"{predicted} (true: {example.obj})")
    print(f"explanation paths: {len(explanation.paths)}, "
          f"causal_claim={explanation.causal_claim}")
    for path in explanation.paths[:3]:
        print("  " + " -> ".join(
            f"{t.subject}-[{t.relation}]->{t.obj}" for t in path))


if __name__ == "__main__":
    main()

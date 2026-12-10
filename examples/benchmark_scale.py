"""Scale benchmark: step time and tape rate vs reservoir size.

Sparse coupling removes the O(n^2) dense matrices, so 100k+ nodes per
block fit comfortably; the entropy tape grows linearly in n (that is
the price of exact reversibility).  Run: python examples/benchmark_scale.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.reservoir import ReversibleChaosReservoir

SIZES = [(64, 200), (1024, 100), (16384, 50), (65536, 20), (131072, 10)]


def main() -> None:
    rng = np.random.default_rng(0)
    print(f"{'nodes/block':>12} {'coupling':>8} {'ms/step':>9} "
          f"{'tape bits/step':>15} {'reverse exact':>14}")
    for n, steps in SIZES:
        coupling = "dense" if n <= 512 else "sparse"
        reservoir = ReversibleChaosReservoir(
            n_per_block=n, input_dim=32, coupling=coupling, seed=0)
        inputs = rng.normal(size=(steps, 32))
        start = time.perf_counter()
        reservoir.run(inputs)
        elapsed = time.perf_counter() - start
        tape_rate = reservoir.tape_bits / steps
        reservoir.reverse_run(inputs)
        exact = (not reservoir.a.any() and not reservoir.b.any()
                 and reservoir.tape_bits == 0)
        print(f"{n:>12} {coupling:>8} {elapsed / steps * 1000:>9.2f} "
              f"{tape_rate:>15.1f} {str(exact):>14}")


if __name__ == "__main__":
    main()

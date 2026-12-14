"""HARU performance benchmark (Task 6 hardening).

Invented corpus only.  Measures, with ``time.perf_counter``
medians on the current machine:

- ``validate_context`` over 50 texts, warm (same texts repeated,
  so any per-text cache in ``integrate`` is hot) and cold (fresh
  distinct texts every repetition, so no cache can help);
- ``integrity_check`` over a 500-record memory;
- ``HaruMemory.add`` scaling: cumulative builds to 100 / 500 /
  1000 records, reported as total ms/record and as the marginal
  ms/record of each segment (0-100, 100-500, 500-1000), which is
  where superlinearity shows up.

Run: ``python3 examples/haru_perf_benchmark.py [--reps N]
[--profile]``.  ``--profile`` adds cProfile top entries for
``validate_context`` and ``integrity_check``.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import platform
import pstats
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire_ocean.haru_context import integrate  # noqa: E402
from fire_ocean.haru_gate import validate_context  # noqa: E402
from fire_ocean.haru_memory import HaruMemory  # noqa: E402
from fire_ocean.haru_ops import integrity_check  # noqa: E402


def texts(n: int, offset: int = 0) -> list[str]:
    return [f"猫{offset + i}が庭にいた。" for i in range(n)]


def median_ms(fn, reps: int) -> tuple[float, list[float]]:
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples), samples


def bench_validate_context(reps: int) -> None:
    warm_texts = texts(50)
    warm_ctx = integrate(warm_texts)
    decision = validate_context(warm_ctx, warm_texts).decision
    med, samples = median_ms(
        lambda: validate_context(warm_ctx, warm_texts), reps)
    print(f"validate_context(50) warm: median {med:.1f} ms "
          f"decision={decision} samples="
          + ",".join(f"{s:.0f}" for s in samples))

    counter = [0]

    def cold() -> None:
        counter[0] += 1
        fresh = texts(50, offset=100_000 * counter[0])
        validate_context(integrate(fresh), fresh)

    med, samples = median_ms(cold, reps)
    print(f"validate_context(50) cold(fresh texts): median "
          f"{med:.1f} ms samples="
          + ",".join(f"{s:.0f}" for s in samples))


def build_memory(n: int) -> HaruMemory:
    memory = HaruMemory()
    for i, text in enumerate(texts(n)):
        memory.add(text, source_id=f"bench-{i}")
    return memory


def bench_integrity(reps: int) -> HaruMemory:
    memory = build_memory(500)
    report = integrity_check(memory)
    med, samples = median_ms(lambda: integrity_check(memory), reps)
    print(f"integrity_check(500): median {med:.1f} ms "
          f"ok={report['ok']} samples="
          + ",".join(f"{s:.0f}" for s in samples))
    return memory


def bench_add(reps: int) -> None:
    checkpoints = (100, 500, 1000)
    cumulative: dict[int, list[float]] = {c: [] for c in checkpoints}
    for _ in range(reps):
        memory = HaruMemory()
        start = time.perf_counter()
        for i, text in enumerate(texts(1000)):
            memory.add(text, source_id=f"bench-{i}")
            if i + 1 in cumulative:
                cumulative[i + 1].append(
                    (time.perf_counter() - start) * 1000.0)
    prev_n, prev_ms = 0, 0.0
    for n in checkpoints:
        med = statistics.median(cumulative[n])
        marginal = (med - prev_ms) / (n - prev_n)
        print(f"add build to {n}: median total {med:.1f} ms "
              f"({med / n:.3f} ms/rec avg; segment "
              f"{prev_n}-{n} marginal {marginal:.3f} ms/rec)")
        prev_n, prev_ms = n, med


def profile(label: str, fn) -> None:
    profiler = cProfile.Profile()
    profiler.enable()
    fn()
    profiler.disable()
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats(
        "cumulative").print_stats(18)
    print(f"--- cProfile {label} ---")
    print("\n".join(stream.getvalue().splitlines()[4:30]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    print(f"python {platform.python_version()} "
          f"{platform.system()} {platform.machine()} "
          f"reps={args.reps}")
    bench_validate_context(args.reps)
    memory = bench_integrity(args.reps)
    bench_add(max(1, min(args.reps, 3)))
    if args.profile:
        warm_texts = texts(50)
        warm_ctx = integrate(warm_texts)
        profile("validate_context(50) warm",
                lambda: validate_context(warm_ctx, warm_texts))
        profile("integrity_check(500)",
                lambda: integrity_check(memory))


if __name__ == "__main__":
    main()

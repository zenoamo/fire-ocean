"""HARU scale benchmark (WALL 3): add / validate_context / integrity.

Invented corpus only.  Measures where superlinearity shows up:

- ``HaruMemory.add`` cumulative build to 1k / 10k records
  (``--max-add 50000`` for the long run), reported as total and
  as marginal ms/record per segment; a flat marginal means the
  per-add cost no longer grows with memory size.
- ``validate_context`` at 50 / 100 / 200 one-claim texts (warm:
  same texts, so ``integrate``'s per-text cache is hot).
- ``integrity_check`` and signed restore (``restore_signed``,
  which re-gates every record) at 500 records.
- Repeated ``stats()`` / ``query()`` on the 10k memory (root
  analysis cost per call).
- ``--profile`` adds cProfile top entries for the marginal add
  at large n, ``validate_context(200)`` and ``integrity_check``.

Run: ``python3 examples/haru_scale_bench.py [--profile]
[--max-add N] [--skip-integrity]``.  Default runtime is well
under ~3 minutes on the development machine; timings are
machine-dependent medians/singles, not pass/fail thresholds.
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


def median_ms(fn, reps: int) -> float:
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def bench_add(max_add: int) -> HaruMemory:
    checkpoints = [c for c in (100, 1000, 5000, 10000, 50000)
                   if c <= max_add]
    if checkpoints[-1] != max_add:
        checkpoints.append(max_add)
    memory = HaruMemory()
    start = time.perf_counter()
    prev_n, prev_ms = 0, 0.0
    for i, text in enumerate(texts(max_add)):
        memory.add(text, source_id=f"bench-{i}")
        if i + 1 in checkpoints:
            total = (time.perf_counter() - start) * 1000.0
            marginal = (total - prev_ms) / (i + 1 - prev_n)
            print(f"add build to {i + 1}: total {total:.0f} ms "
                  f"({total / (i + 1):.3f} ms/rec avg, "
                  f"{1000.0 * (i + 1) / total:.0f} rec/s; segment "
                  f"{prev_n}-{i + 1} marginal "
                  f"{marginal:.3f} ms/rec)")
            prev_n, prev_ms = i + 1, total
    return memory


def bench_validate_context() -> None:
    for n in (50, 100, 200):
        tx = texts(n)
        ctx = integrate(tx)
        decision = validate_context(ctx, tx).decision
        med = median_ms(lambda: validate_context(ctx, tx), 3)
        print(f"validate_context({n} claims) warm: median "
              f"{med:.1f} ms decision={decision}")


def bench_integrity_and_signed() -> None:
    memory = HaruMemory()
    for i, text in enumerate(texts(500)):
        memory.add(text, source_id=f"bench-{i}")
    report = integrity_check(memory)
    med = median_ms(lambda: integrity_check(memory), 3)
    print(f"integrity_check(500): median {med:.0f} ms "
          f"ok={report['ok']}")
    key = b"scale-bench-key-0123456789abcdef"
    envelope = memory.checkpoint_signed(key)
    restored = HaruMemory.restore_signed(envelope, key)
    med = median_ms(
        lambda: HaruMemory.restore_signed(envelope, key), 3)
    print(f"restore_signed(500): median {med:.0f} ms "
          f"status={restored.status} "
          f"records={len(restored.memory.records)}")


def bench_reads(memory: HaruMemory) -> None:
    n = len(memory.records)
    med = median_ms(memory.stats, 5)
    print(f"stats() at {n} records: median {med:.1f} ms/call")
    med = median_ms(lambda: memory.query("猫0"), 5)
    print(f"query() at {n} records: median {med:.1f} ms/call")


def profile(label: str, fn) -> None:
    profiler = cProfile.Profile()
    profiler.enable()
    fn()
    profiler.disable()
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats(
        "tottime").print_stats(14)
    print(f"--- cProfile {label} (by tottime) ---")
    print("\n".join(stream.getvalue().splitlines()[4:24]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-add", type=int, default=10000)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--skip-integrity", action="store_true")
    args = parser.parse_args()
    print(f"python {platform.python_version()} "
          f"{platform.system()} {platform.machine()}")
    memory = bench_add(args.max_add)
    bench_reads(memory)
    bench_validate_context()
    if not args.skip_integrity:
        bench_integrity_and_signed()
    if args.profile:
        base = len(memory.records)

        def marginal_adds() -> None:
            for i in range(200):
                memory.add(f"犬{base + i}が庭にいた。",
                           source_id=f"prof-{base + i}")

        profile(f"add x200 at n~{base}", marginal_adds)
        tx = texts(200)
        ctx = integrate(tx)
        profile("validate_context(200)",
                lambda: validate_context(ctx, tx))
        small = HaruMemory()
        for i, text in enumerate(texts(500)):
            small.add(text, source_id=f"bench-{i}")
        profile("integrity_check(500)",
                lambda: integrity_check(small))


if __name__ == "__main__":
    main()

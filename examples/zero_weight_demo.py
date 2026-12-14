"""Zero-weight declaration demo.

宣言: パラメータ（重み）は一切使わない。重みゼロ。

Run: python examples/zero_weight_demo.py
No network, no API keys, no model files, no learned
parameters.  Same input 100x -> identical output hash.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fire_ocean.haru_router import StubLLM, TieredRouter
from fire_ocean.haru_trace import EXTENDED_SCENARIOS, Tracer
from fire_ocean.haru_zero_weight import run_audit

EXTRA_CASES = (
    ("metaphor-markerless", "時間は金だ。"),
    ("metaphor-literal", "東京は日本の首都だ。"),
    ("opinion", "この店は本当に素晴らしい。"),
    ("speculation-adverb", "おそらく彼は知っている。"),
)


def decision_fingerprint(router: TieredRouter, texts) -> str:
    rows = []
    for text in texts:
        d = router.route(text)
        rows.append([text, d.tier, d.outcome, d.reason_code])
    blob = json.dumps(rows, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    audit = run_audit(repo)

    print("=" * 64)
    print("  宣言 / DECLARATION")
    print("  パラメータ（重み）は一切使わない。重みゼロ。")
    print("  No learned parameters. Zero weights.")
    print("=" * 64)
    print(f"  modules scanned      : {audit.modules_scanned} "
          f"({audit.total_lines} lines)")
    print(f"  imports              : "
          f"{', '.join(sorted(audit.imports))}")
    print(f"  ML frameworks        : none "
          f"(banned found: {audit.banned_imports_found or '[]'})")
    print(f"  model files          : "
          f"{audit.model_files_found or 'none'}")
    print(f"  human prior (strings): {audit.string_constants} "
          f"readable constants in source")
    print(f"  hand-set numerics    : {audit.numeric_constants} "
          f"named constants, none fitted")
    print(f"  LEARNED PARAMETERS   : {audit.learned_parameters}")
    print()

    cases = [(name, text) for name, text, _ in EXTENDED_SCENARIOS]
    cases += list(EXTRA_CASES)
    router = TieredRouter(llm=StubLLM(), tracer=Tracer(dsn=""))
    print(f"  {'case':<22} {'tier':<6} {'outcome':<8} "
          f"{'kinds':<24} {'reason':<20} ms")
    latencies = []
    for name, text in cases:
        start = time.perf_counter()
        d = router.route(text)
        ms = (time.perf_counter() - start) * 1000
        latencies.append(ms)
        kinds = ",".join(d.claim_kinds) or "-"
        print(f"  {name:<22} {d.tier:<6} {d.outcome:<8} "
              f"{kinds:<24} {d.reason_code:<20} {ms:.2f}")
    print(f"  mean latency: {sum(latencies)/len(latencies):.2f} ms"
          f"  (no network, no API calls)")
    print()

    texts = [text for _name, text in cases]
    hashes = {decision_fingerprint(
        TieredRouter(llm=StubLLM(), tracer=Tracer(dsn="")), texts)
        for _ in range(100)}
    print(f"  determinism: 100 runs -> {len(hashes)} unique "
          f"output hash")
    print(f"  sha256: {next(iter(hashes))}")
    print()
    print("  Zero weights. Every decision above is a rule you")
    print("  can read, diff, and blame by line number.")
    return 0 if audit.ok and len(hashes) == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Fire Ocean x AegisProof-mini demo (independent-repo integration).

Learns ゼロ知識証明 from the simulated web, adjudicates the rival
is_a claims, then:
  1. proves the decision outcome with Groth16 without revealing
     the evidence or the adjudication axes, and shows tampering
     with the outcome / commitment fails verification;
  2. hash-chains the audit log + provenance snapshot, anchors the
     decision commitment in the chain, seals the head with
     ML-DSA-87, and shows rewriting history is detected.

Requires node and a sibling AegisProof-mini checkout (or
$AEGISPROOF_MINI_PATH).  First run compiles the decision circuit
and runs a development ceremony, cached under security/build/.
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire_ocean.aegis import (AegisBridge, SealedLog, build_attestation,
                              verify_attestation)
from fire_ocean.web_cycle import KnowledgeCycle, seed_graph


def main() -> int:
    bridge = AegisBridge()
    info = bridge.call("info")
    print(f"AegisProof-mini {info['aegisVersion']} at {info['aegisRoot']}")

    cycle = KnowledgeCycle(graph=seed_graph())
    cycle.learn_term("ゼロ知識証明")
    corrections = cycle.correct_contradictions()
    print(f"answer: {cycle.answer('ゼロ知識証明', 'is_a')}, "
          f"corrections: {len(corrections)}")

    winner = ("ゼロ知識証明", "is_a", "暗号技術")
    rival = ("ゼロ知識証明", "is_a", "機械学習")
    attestation = build_attestation(cycle, winner, rival, bridge)
    print(f"outcome={attestation.outcome} "
          f"commitment={attestation.commitment[:24]}...")
    print(f"proof verifies: {verify_attestation(attestation, bridge)}")
    tampered = copy.deepcopy(attestation)
    tampered.outcome = 0
    print(f"tampered outcome verifies: "
          f"{verify_attestation(tampered, bridge)}")

    keys = bridge.call("mldsa-keygen")
    log = SealedLog()
    log.append_cycle_snapshot(cycle)
    log.append_attestation(attestation)
    seal = log.seal(bridge, keys["secretKey"])
    print(f"sealed {len(log.entries)} entries, head={seal['head'][:24]}...")
    print(f"seal verifies: "
          f"{SealedLog.verify_seal(log.entries, seal, keys['publicKey'], bridge)}")
    rewritten = copy.deepcopy(log.entries)
    rewritten[0]["payload"]["detail"] = "rewritten history"
    print(f"rewritten history verifies: "
          f"{SealedLog.verify_seal(rewritten, seal, keys['publicKey'], bridge)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

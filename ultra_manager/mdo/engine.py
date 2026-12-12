"""Proposal-only Multi-Delta Optimization entry point.

The engine returns candidates. It does not validate them and it does
not call the runtime.
"""

from __future__ import annotations

from ultra_manager.mdo.delta import Proposal
from ultra_manager.mdo.optimizer import generate
from ultra_manager.mdo.policies import load_policies


class MDOEngine:
    def __init__(self, policy_overrides: dict | None = None) -> None:
        self.policies = load_policies(policy_overrides)

    def propose(self, snapshot: dict) -> list[Proposal]:
        if not isinstance(snapshot, dict):
            raise TypeError("snapshot must be an object")
        proposals = generate(snapshot, self.policies)
        for proposal in proposals:
            if proposal.mode != "proposal_only" or proposal.claimed_improvement is not None:
                raise RuntimeError("MDO produced an executable claim")
        return proposals

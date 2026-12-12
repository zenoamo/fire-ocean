"""Delta names and proposal records.

``claimed_improvement`` is always null. A proposal is not a measurement
of a speedup.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


DELTA_NAMES = ("network", "compute", "memory", "queue")
KINDS = ("measured", "estimated", "configured", "unavailable", "derived")


@dataclass(frozen=True)
class Metric:
    name: str
    value: int | float | str | bool | None
    kind: str
    unit: str

    def to_dict(self) -> dict:
        if self.kind not in KINDS:
            raise ValueError(f"unknown metric kind {self.kind}")
        return asdict(self)


@dataclass(frozen=True)
class Delta:
    name: str
    action: str
    value: int | float | str | bool | None
    unit: str

    def to_dict(self) -> dict:
        if self.name not in DELTA_NAMES:
            raise ValueError(f"unknown delta {self.name}")
        return asdict(self)


@dataclass(frozen=True)
class Interaction:
    code: str
    deltas: tuple[str, ...]
    note: str

    def to_dict(self) -> dict:
        return {"code": self.code, "deltas": list(self.deltas), "note": self.note}


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    mode: str
    deltas: tuple[Delta, ...]
    rationale: str
    inputs: tuple[Metric, ...]
    interactions: tuple[Interaction, ...]
    claimed_improvement: None = None

    def to_dict(self) -> dict:
        return {
            "proposal_id": self.proposal_id,
            "mode": self.mode,
            "deltas": [delta.to_dict() for delta in self.deltas],
            "rationale": self.rationale,
            "inputs": [metric.to_dict() for metric in self.inputs],
            "interactions": [item.to_dict() for item in self.interactions],
            "claimed_improvement": None,
        }

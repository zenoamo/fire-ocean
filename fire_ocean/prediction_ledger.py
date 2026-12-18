"""Append-only predictions. A frozen outcome is not edited in place.

A later change allocates a new ``prediction_id``. The previous
record stays. Timestamps are wall-clock values and are not a
measurement of the hypothesis.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from dataclasses import dataclass, field


MODEL_VERSION = "active-identification-v1"


@dataclass
class PredictionLedger:
    records: list[dict] = field(default_factory=list)
    _by_id: dict[str, dict] = field(default_factory=dict)

    def freeze(
        self,
        *,
        experiment_id: str,
        candidate_id: str,
        hypothesis_id: str,
        predicted_outcome: str | None,
        hypothesis_version: str,
        training_data_hash: str,
        observation_conditions: dict,
        random_seed: int,
    ) -> str:
        prediction_id = f"pred-{len(self.records):06d}"
        record = {
            "prediction_id": prediction_id,
            "experiment_id": experiment_id,
            "candidate_id": candidate_id,
            "hypothesis_id": hypothesis_id,
            "predicted_outcome": predicted_outcome,
            "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": MODEL_VERSION,
            "hypothesis_version": hypothesis_version,
            "training_data_hash": training_data_hash,
            "observation_conditions": deepcopy(observation_conditions),
            "random_seed": random_seed,
            "prediction_status": "frozen",
            "supersedes": None,
        }
        self.records.append(record)
        self._by_id[prediction_id] = record
        return prediction_id

    def supersede(
        self,
        prediction_id: str,
        *,
        predicted_outcome: str | None,
        hypothesis_version: str,
    ) -> str:
        """Keep ``prediction_id`` and store a new frozen prediction."""
        previous = self._by_id[prediction_id]
        new_id = self.freeze(
            experiment_id=previous["experiment_id"],
            candidate_id=previous["candidate_id"],
            hypothesis_id=previous["hypothesis_id"],
            predicted_outcome=predicted_outcome,
            hypothesis_version=hypothesis_version,
            training_data_hash=previous["training_data_hash"],
            observation_conditions=previous["observation_conditions"],
            random_seed=previous["random_seed"],
        )
        self._by_id[new_id]["supersedes"] = prediction_id
        return new_id

    def get(self, prediction_id: str) -> dict:
        return deepcopy(self._by_id[prediction_id])

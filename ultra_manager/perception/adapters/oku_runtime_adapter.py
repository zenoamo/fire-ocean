"""Run perception as a cancellable batch under the OKU scheduler.

The kernel executor is not modified. A batch is several text slices
that share one job id.
"""

from __future__ import annotations

from ultra_manager.oku_runtime.scheduler import Scheduler
from ultra_manager.perception.pipeline.orchestrator import PerceptionOrchestrator


def run_job(text: str, *, job_id: str, config: dict | None = None, source_id: str = "job", scheduler: Scheduler | None = None) -> dict:
    owned = scheduler or Scheduler()
    owned.begin(job_id)
    orchestrator = PerceptionOrchestrator(config)
    try:
        batch = max(1, int((config or {}).get("batch_chars") or orchestrator.config["batch_chars"]))
        parts = [text[index : index + batch] for index in range(0, len(text), batch)] or [text]
        runs = []
        for index, part in enumerate(parts):
            if orchestrator.cancelled:
                break
            runs.append(orchestrator.run_text(part, source_id=f"{source_id}:{index}").to_dict())
        return {"job_id": job_id, "parts": len(runs), "runs": runs, "ok": all(item["ok"] for item in runs)}
    finally:
        owned.end(job_id)

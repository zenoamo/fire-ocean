"""Decide whether a task may run again.

A task that already started without a stored result is indeterminate.
It is not retried, even when the caller marked it idempotent, because
idempotency was not demonstrated for a half-finished mix.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetryDecision:
    action: str
    reason: str


def decide_retry(
    *,
    state: str,
    started: bool,
    has_result: bool,
    idempotent: bool,
    attempts: int,
    max_retries: int,
) -> RetryDecision:
    if has_result or state == "COMPLETED":
        return RetryDecision("keep", "a result is already stored")
    if state == "CANCELLED":
        return RetryDecision("stop", "the task was cancelled")
    if started and not has_result:
        return RetryDecision(
            "indeterminate",
            "execution started and no result was stored; refusing automatic retry",
        )
    if attempts > max_retries:
        return RetryDecision("stop", "retry limit reached")
    if state in ("FAILED", "ASSIGNED", "RETRYING") and not started:
        return RetryDecision("retry", "the task has no stored execution")
    return RetryDecision("stop", f"state {state} is not retried")

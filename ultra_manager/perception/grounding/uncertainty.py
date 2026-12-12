"""Uncertainty labels. Missing values stay UNKNOWN."""

from ultra_manager.perception.records import Uncertainty

STATUSES = tuple(item.value for item in Uncertainty)


def label_of(item: dict) -> str:
    return item.get("uncertainty") or item.get("uncertainty_status") or Uncertainty.UNKNOWN.value

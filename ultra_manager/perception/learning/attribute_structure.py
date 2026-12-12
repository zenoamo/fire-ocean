"""Attribute names and units, separate from the values they carry."""

from __future__ import annotations


_NAMES = {
    "温度": "temperature",
    "質量": "mass",
    "長さ": "length",
    "圧力": "pressure",
    "速度": "speed",
    "temperature": "temperature",
    "mass": "mass",
    "length": "length",
    "pressure": "pressure",
    "speed": "speed",
}


def canonicalize(attribute: dict) -> dict:
    name = _NAMES.get(str(attribute.get("name")), str(attribute.get("name")))
    unit = attribute.get("unit")
    return {
        "name": name,
        "unit": unit,
        "raw_unit": attribute.get("raw_unit"),
        "unit_valid": attribute.get("unit_valid") is True and unit is not None,
        "value": attribute.get("value"),
        "polarity": attribute.get("polarity") or "positive",
    }


def structure_key(attributes: list[dict]) -> tuple:
    """Names, units, and polarity. Values are not part of the structure."""
    rows = [canonicalize(item) for item in attributes]
    return tuple(sorted((item["name"], item["unit"], item["polarity"]) for item in rows))


def structure_record(attributes: list[dict]) -> list[dict]:
    rows = [canonicalize(item) for item in attributes]
    rows.sort(key=lambda item: (item["name"], str(item["unit"]), item["polarity"]))
    return [
        {"name": item["name"], "unit": item["unit"], "polarity": item["polarity"], "unit_valid": item["unit_valid"]}
        for item in rows
    ]

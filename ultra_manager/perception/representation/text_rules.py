"""Deterministic Japanese and English patterns.

A match records what the text says. It does not confirm the world,
and order is not causation.
"""

from __future__ import annotations

import datetime as dt
import re
import time

from ultra_manager.perception.records import (
    EXTRACTION_METHOD,
    Span,
    Uncertainty,
    stable_id,
    uncalibrated,
)


TYPE_WORDS = {
    "都市": "place",
    "場所": "place",
    "人物": "person",
    "組織": "organization",
    "物体": "physical_object",
    "数学的対象": "mathematical_object",
    "抽象概念": "abstract_concept",
}
AMBIGUOUS = {
    "バンク": (("place", "川岸"), ("organization", "金融機関")),
    "ジャガー": (("physical_object", "動物"), ("physical_object", "自動車")),
}
UNIT_MAP = (
    ("m/s", "metre_per_second"),
    ("°C", "degree_celsius"),
    ("℃", "degree_celsius"),
    ("kg", "kilogram"),
    ("cm", "centimetre"),
    ("mm", "millimetre"),
    ("Pa", "pascal"),
    ("度", "degree_celsius"),
    ("g", "gram"),
    ("m", "metre"),
)
OBJECT_PREFIXES = ("物体", "試料", "基板", "部品", "装置", "筐体")
_COPula = re.compile(
    r"^(?P<head>.+?)は(?P<label>都市|場所|人物|組織|物体|数学的対象|抽象概念)である。?$"
)
_UNKNOWN = re.compile(r"^(?P<head>.+?)は対象である。?$")
_AMBIGUOUS = re.compile(r"^(?P<head>.+?)は.+でも.+でもあり得る。?$")
_ATTR = re.compile(
    r"(?P<subject>[^。、]{1,40}?)の(?P<name>温度|質量|長さ|圧力|速度)は"
    r"(?P<value>-?\d+(?:\.\d+)?)(?P<unit>m/s|°C|℃|kg|cm|mm|Pa|度|g|m)"
    r"(?P<neg>ではない|でない)?"
)
_ATTR_RAW = re.compile(
    r"(?P<subject>[^。、]{1,40}?)の(?P<name>温度|質量|長さ|圧力|速度)は"
    r"(?P<value>-?\d+(?:\.\d+)?)(?P<unit>[^。\s]{1,12})"
)
_ISO = re.compile(r"(?P<day>\d{4}-\d{2}-\d{2})(?:T(?P<clock>\d{2}:\d{2}(?::\d{2})?)Z?)?")
_REL = re.compile(r"その(?P<count>\d+)(?P<unit>日|時間|分)後")
_AFTER = re.compile(r"(?P<cause>[^。]{1,40}?)のあと(?P<effect>[^。]{1,40}?)が起きた")
_ORG = re.compile(r"([一-龥A-Za-z0-9A-Za-z]{2,40}(?:製作所|会社|大学|研究所))")
_EN_ATTR = re.compile(
    r"the temperature of (?P<subject>[A-Za-z0-9_-]+) is (?P<value>-?\d+(?:\.\d+)?) degrees",
    re.IGNORECASE,
)
_EN_IN = re.compile(r"(?P<subject>[A-Za-z0-9_-]+) is inside (?P<object>[A-Za-z0-9_-]+)")


def extract_document(sentences: list[Span], source_id: str) -> dict:
    entities: list[dict] = []
    attributes: list[dict] = []
    relations: list[dict] = []
    temporals: list[dict] = []
    events: list[dict] = []
    hypotheses: list[dict] = []
    seen: set[tuple] = set()
    last_absolute: str | None = None
    entity_seconds = 0.0
    relation_seconds = 0.0
    temporal_seconds = 0.0
    joined = "\n".join(sentence.text for sentence in sentences)
    document_disclaimer = "因果は不明" in joined or "断定できない" in joined
    for sentence in sentences:
        text = sentence.text.strip()
        if not text:
            continue
        started = time.perf_counter()
        if _take_ambiguous(text, sentence, source_id, entities, seen):
            entity_seconds += time.perf_counter() - started
            continue
        _take_copula(text, sentence, source_id, entities, seen)
        _take_unknown(text, sentence, source_id, entities, seen)
        _take_attributes(text, sentence, source_id, entities, attributes, seen)
        _take_organizations(text, sentence, source_id, entities, seen)
        entity_seconds += time.perf_counter() - started
        started = time.perf_counter()
        _take_english(text, sentence, source_id, entities, attributes, relations, seen)
        _take_relations(text, sentence, source_id, entities, relations, seen)
        relation_seconds += time.perf_counter() - started
        started = time.perf_counter()
        last_absolute = _take_time(
            text, sentence, source_id, entities, temporals, events, hypotheses, seen, last_absolute, document_disclaimer
        )
        temporal_seconds += time.perf_counter() - started
    return {
        "entities": entities,
        "attributes": attributes,
        "relations": relations,
        "temporals": temporals,
        "events": events,
        "hypotheses": hypotheses,
        "measurements": {
            "entity_extraction_s": entity_seconds,
            "relation_extraction_s": relation_seconds,
            "temporal_extraction_s": temporal_seconds,
            "note": "Japanese attributes are inside entity_extraction_s. English patterns are inside relation_extraction_s.",
        },
    }


def _add_entity(bucket, seen, *, source_id, span, surface, name, entity_type, uncertainty, score=0.7, candidates=None):
    key = (name, entity_type)
    if key in seen:
        return None
    seen.add(key)
    item = {
        "entity_id": stable_id("ent", source_id, name, entity_type, span.start if span else 0),
        "surface_form": surface,
        "normalized_name": name,
        "entity_type": entity_type,
        "source_span": None if span is None else span.to_dict(),
        "confidence": uncalibrated(score, "extraction_confidence"),
        "extraction_method": EXTRACTION_METHOD,
        "uncertainty": uncertainty,
        "polarity": "positive",
        "candidates": candidates,
        "provenance": None,
    }
    bucket.append(item)
    return item


def _take_ambiguous(text, span, source_id, entities, seen) -> bool:
    match = _AMBIGUOUS.match(text)
    if not match or match.group("head") not in AMBIGUOUS:
        return False
    head = match.group("head")
    senses = AMBIGUOUS[head]
    listed = [{"entity_type": kind, "normalized_name": name} for kind, name in senses]
    for kind, name in senses:
        _add_entity(
            entities, seen, source_id=source_id, span=span, surface=head, name=name,
            entity_type=kind, uncertainty=Uncertainty.AMBIGUOUS.value, score=0.4, candidates=listed,
        )
    return True


def _take_copula(text, span, source_id, entities, seen) -> None:
    match = _COPula.match(text)
    if not match:
        return
    _add_entity(
        entities, seen, source_id=source_id, span=span, surface=match.group("head"),
        name=match.group("head"), entity_type=TYPE_WORDS[match.group("label")],
        uncertainty=Uncertainty.SUPPORTED.value,
    )


def _take_unknown(text, span, source_id, entities, seen) -> None:
    match = _UNKNOWN.match(text)
    if not match:
        return
    _add_entity(
        entities, seen, source_id=source_id, span=span, surface=match.group("head"),
        name=match.group("head"), entity_type="unknown", uncertainty=Uncertainty.UNKNOWN.value, score=0.3,
    )


def _take_attributes(text, span, source_id, entities, attributes, seen) -> None:
    matches = list(_ATTR.finditer(text))
    if not matches:
        for raw in _ATTR_RAW.finditer(text):
            if raw.group("unit") in {item[0] for item in UNIT_MAP}:
                continue
            _store_attribute(raw, span, source_id, entities, attributes, seen, mapped=None)
        return
    for match in matches:
        mapped = dict(UNIT_MAP).get(match.group("unit"))
        if match.group("unit") in {"度", "℃", "°C"} and match.group("name") != "温度":
            mapped = None
        _store_attribute(match, span, source_id, entities, attributes, seen, mapped=mapped)


def _store_attribute(match, span, source_id, entities, attributes, seen, mapped) -> None:
    subject = match.group("subject")
    raw_unit, stripped_neg = _clean_unit(match.group("unit"))
    mapped = dict(UNIT_MAP).get(raw_unit)
    if raw_unit in {"度", "℃", "°C"} and match.group("name") != "温度":
        mapped = None
    number = _number(match.group("value"))
    negative = bool(match.groupdict().get("neg")) or stripped_neg
    entity_type = "physical_object" if subject.startswith(OBJECT_PREFIXES) else "unknown"
    _add_entity(
        entities, seen, source_id=source_id, span=span, surface=subject, name=subject,
        entity_type=entity_type, uncertainty=Uncertainty.SUPPORTED.value,
    )
    _add_entity(
        entities, seen, source_id=source_id, span=span, surface=match.group("value"),
        name=str(number), entity_type="number", uncertainty=Uncertainty.SUPPORTED.value, score=0.8,
    )
    names = {
        "温度": "temperature",
        "質量": "mass",
        "長さ": "length",
        "圧力": "pressure",
        "速度": "speed",
    }
    attributes.append({
        "attribute_id": stable_id("attr", source_id, subject, match.group("name"), number, raw_unit, negative),
        "subject": subject,
        "name": names[match.group("name")],
        "value": number,
        "raw_unit": raw_unit,
        "unit": mapped,
        "unit_valid": mapped is not None,
        "polarity": "negative" if negative else "positive",
        "uncertainty": Uncertainty.REFUTED.value if negative else Uncertainty.SUPPORTED.value,
        "source_span": span.to_dict(),
        "confidence": uncalibrated(0.75, "extraction_confidence"),
        "extraction_method": EXTRACTION_METHOD,
        "provenance": None,
        "note": "value and unit are separate; a negated clause is not stored as a positive measurement",
    })


def _take_english(text, span, source_id, entities, attributes, relations, seen) -> None:
    for match in _EN_ATTR.finditer(text):
        number = _number(match.group("value"))
        subject = match.group("subject")
        _add_entity(entities, seen, source_id=source_id, span=span, surface=subject, name=subject,
                    entity_type="physical_object", uncertainty=Uncertainty.SUPPORTED.value)
        attributes.append({
            "attribute_id": stable_id("attr", source_id, subject, "temperature", number, "degrees", False),
            "subject": subject, "name": "temperature", "value": number, "raw_unit": "degrees",
            "unit": None, "unit_valid": False, "polarity": "positive",
            "uncertainty": Uncertainty.SUPPORTED.value, "source_span": span.to_dict(),
            "confidence": uncalibrated(0.7, "extraction_confidence"),
            "extraction_method": EXTRACTION_METHOD, "provenance": None,
            "note": "the English word degrees is not mapped to a specific scale",
        })
    for match in _EN_IN.finditer(text):
        _link(relations, entities, seen, source_id, span, match.group("subject"), "physical_object",
              match.group("object"), "physical_object", "located_inside")


def _take_relations(text, span, source_id, entities, relations, seen) -> None:
    for subject, rest in _clauses(text):
        inside = re.match(r"(.+?)の内部に存在する", rest)
        if inside and subject:
            _link(relations, entities, seen, source_id, span, subject, _object_type(subject),
                  inside.group(1), _object_type(inside.group(1)), "located_inside")
            continue
        lives = re.match(r"(.+?)に住", rest)
        if lives and subject:
            _link(relations, entities, seen, source_id, span, subject, "person", lives.group(1), "place", "lives_in")
            continue
        member = re.match(r"(.+?)に所属", rest)
        if member and subject:
            _link(relations, entities, seen, source_id, span, subject, "person", member.group(1), "organization", "member_of")
            continue
        located = re.match(r"(.+?)にある", rest)
        if located and subject:
            _link(relations, entities, seen, source_id, span, subject, _object_type(subject),
                  located.group(1), "place", "located_at")


def _link(relations, entities, seen, source_id, span, subject, subject_type, obj, object_type, predicate) -> None:
    _add_entity(entities, seen, source_id=source_id, span=span, surface=subject, name=subject,
                entity_type=subject_type, uncertainty=Uncertainty.SUPPORTED.value)
    _add_entity(entities, seen, source_id=source_id, span=span, surface=obj, name=obj,
                entity_type=object_type, uncertainty=Uncertainty.SUPPORTED.value)
    relations.append({
        "relation_id": stable_id("rel", source_id, subject, predicate, obj),
        "subject": subject,
        "predicate": predicate,
        "object": obj,
        "direction": "subject_to_object",
        "polarity": "positive",
        "uncertainty": Uncertainty.SUPPORTED.value,
        "candidates": None,
        "source_span": span.to_dict(),
        "confidence": uncalibrated(0.7, "relation_confidence"),
        "extraction_method": EXTRACTION_METHOD,
        "provenance": None,
    })


def _take_organizations(text, span, source_id, entities, seen) -> None:
    for match in _ORG.finditer(text):
        name = match.group(1)
        _add_entity(entities, seen, source_id=source_id, span=span, surface=name, name=name,
                    entity_type="organization", uncertainty=Uncertainty.SUPPORTED.value, score=0.6)


def _take_time(text, span, source_id, entities, temporals, events, hypotheses, seen, last_absolute, document_disclaimer):
    causal_status = "temporal_precedence_only"
    if "因果は不明" in text or "断定できない" in text:
        causal_status = "not_identified"
    elif "実験" in text and "支持" in text:
        causal_status = "source_reports_experiment"
    if document_disclaimer and causal_status != "source_reports_experiment":
        causal_status = "not_identified"
    for match in _ISO.finditer(text):
        value = match.group("day") if not match.group("clock") else f"{match.group('day')}T{match.group('clock')}"
        last_absolute = value
        _add_entity(entities, seen, source_id=source_id, span=span, surface=value, name=value,
                    entity_type="time", uncertainty=Uncertainty.SUPPORTED.value, score=0.9)
        temporals.append(_temporal(source_id, span, "absolute", value, Uncertainty.SUPPORTED.value, observed=True))
        if "始" in text:
            events.append(_event(source_id, span, "start", participants=[], start=("absolute", value), end=None,
                                 uncertainty=Uncertainty.SUPPORTED.value))
    relative = _REL.search(text)
    if relative:
        count = int(relative.group("count"))
        unit = {"日": "day", "時間": "hour", "分": "minute"}[relative.group("unit")]
        temporals.append(_temporal(source_id, span, "relative", f"{count} {unit}", Uncertainty.SUPPORTED.value, observed=True,
                                    anchor=last_absolute))
        inferred = _shift(last_absolute, count, unit) if last_absolute else None
        end = None
        event_uncertainty = Uncertainty.UNKNOWN.value
        if inferred:
            end = {"kind": "inferred", "value": inferred, "uncertainty": Uncertainty.INFERRED.value,
                   "anchor": last_absolute, "observed": False}
            temporals.append(_temporal(source_id, span, "inferred", inferred, Uncertainty.INFERRED.value, observed=False,
                                        anchor=last_absolute))
            event_uncertainty = Uncertainty.INFERRED.value
        if "終" in text or "終わ" in text:
            events.append(_event(source_id, span, "end", participants=[], start=None, end=end,
                                 uncertainty=event_uncertainty))
    after = _AFTER.search(text)
    if after:
        cause, effect = after.group("cause"), after.group("effect")
        temporal = _temporal(source_id, span, "precedence", f"{cause}->{effect}", Uncertainty.SUPPORTED.value, observed=True)
        temporals.append(temporal)
        events.append(_event(source_id, span, "occurrence", participants=[cause, effect], start=None, end=None,
                             uncertainty=Uncertainty.SUPPORTED.value))
        hypotheses.append({
            "hypothesis_id": stable_id("hyp", source_id, cause, effect, causal_status),
            "cause_candidate": cause,
            "effect_candidate": effect,
            "supporting_evidence": [temporal["temporal_id"]],
            "contradicting_evidence": [],
            "assumptions": ["temporal order is not a causal identification"],
            "confounders": [],
            "validation_status": causal_status,
            "uncertainty": Uncertainty.HYPOTHESIS.value,
            "causal_claim": False,
            "source_span": span.to_dict(),
            "confidence": uncalibrated(0.2, "relation_confidence"),
            "extraction_method": EXTRACTION_METHOD,
            "provenance": None,
        })
    if _ISO.search(text) is None and relative is None and any(token in text for token in ("時刻", "時間", "いつ")):
        temporals.append(_temporal(source_id, span, "absolute", None, Uncertainty.UNKNOWN.value, observed=False))
    return last_absolute


def _temporal(source_id, span, kind, value, uncertainty, *, observed, anchor=None) -> dict:
    return {
        "temporal_id": stable_id("time", source_id, kind, value, span.start, observed),
        "kind": kind,
        "value": value,
        "anchor": anchor,
        "observed": observed,
        "uncertainty": uncertainty,
        "source_span": span.to_dict(),
        "confidence": uncalibrated(0.8 if observed and value is not None else 0.2, "temporal_confidence"),
        "extraction_method": EXTRACTION_METHOD,
        "provenance": None,
    }


def _event(source_id, span, event_type, participants, start, end, uncertainty) -> dict:
    return {
        "event_id": stable_id("evt", source_id, event_type, span.start, str(start), str(end)),
        "participants": participants,
        "event_type": event_type,
        "start_time": None if start is None else {"kind": start[0], "value": start[1], "observed": True},
        "end_time": end,
        "preconditions": [],
        "observed_effects": [],
        "source_ids": [source_id],
        "confidence": uncalibrated(0.6, "temporal_confidence"),
        "uncertainty_status": uncertainty,
        "causal_claim": False,
        "source_span": span.to_dict(),
        "extraction_method": EXTRACTION_METHOD,
        "provenance": None,
    }


def _shift(anchor: str, count: int, unit: str) -> str | None:
    try:
        if "T" in anchor:
            moment = dt.datetime.fromisoformat(anchor)
            delta = {"day": dt.timedelta(days=count), "hour": dt.timedelta(hours=count), "minute": dt.timedelta(minutes=count)}[unit]
            return (moment + delta).isoformat()
        day = dt.date.fromisoformat(anchor)
        if unit == "day":
            return (day + dt.timedelta(days=count)).isoformat()
        return None
    except ValueError:
        return None


def _clauses(text: str) -> list[tuple[str | None, str]]:
    body = text.strip("。！？!? ")
    subject = None
    rows = []
    for part in [item for item in body.split("、") if item]:
        matched = re.match(r"(.+?)は(.+)$", part)
        if matched and "の" not in matched.group(1):
            subject = matched.group(1)
            rows.append((subject, matched.group(2)))
        else:
            rows.append((subject, part))
    return rows


def _object_type(name: str) -> str:
    if name.startswith(OBJECT_PREFIXES):
        return "physical_object"
    return "physical_object"


def _clean_unit(unit: str) -> tuple[str, bool]:
    negative = unit.endswith("ではない") or unit.endswith("でない")
    for suffix in ("ではない", "でない", "である", "です"):
        if unit.endswith(suffix):
            return unit[: -len(suffix)], negative
    return unit, negative


def _number(text: str) -> int | float:
    value = float(text)
    if value.is_integer():
        return int(value)
    return value

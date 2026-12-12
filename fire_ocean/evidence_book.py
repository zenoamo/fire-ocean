"""Provenance-tracked evidence for structural claims.

This is not a truth-discovery system and it does not replace the
frozen adjudication in ``web_cycle``.  It records who said what,
refuses to treat repeated records from the same source as
independent support, keeps contradictions instead of silently
dropping them, and never emits a causal claim.

Association versus intervention is reported as two numbers.
``causal_claim`` is always False: an association that disappears
under an intervention is a failed prediction, not a cause that
was discovered, and an association that remains is still only
an association.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvidenceRecord:
    subject: str
    relation: str
    obj: str
    source_id: str
    copy_id: str = ""
    note: str = ""


@dataclass
class EvidenceBook:
    """Independent support is one count per source id.

    A second copy of the same (subject, relation, object, source)
    is stored in ``duplicates_ignored`` and does not raise
    confidence.  Distinct sources that agree each count once.
    This does not detect paraphrases under different source ids;
    that remains the known collusion gap.
    """

    records: list[EvidenceRecord] = field(default_factory=list)
    duplicates_ignored: int = 0
    causal_claim: bool = False
    _seen: set[tuple[str, str, str, str]] = field(default_factory=set)

    def add(self, subject: str, relation: str, obj: str,
            source_id: str, copy_id: str = "",
            note: str = "") -> bool:
        if not (subject.strip() and relation.strip() and obj.strip()
                and source_id.strip()):
            raise ValueError("evidence fields must be non-empty")
        key = (subject, relation, obj, source_id)
        if key in self._seen:
            self.duplicates_ignored += 1
            return False
        self._seen.add(key)
        self.records.append(EvidenceRecord(
            subject, relation, obj, source_id, copy_id, note))
        return True

    def sources_for(self, subject: str, relation: str,
                    obj: str) -> set[str]:
        return {rec.source_id for rec in self.records
                if rec.subject == subject and rec.relation == relation
                and rec.obj == obj}

    def objects_for(self, subject: str, relation: str) -> set[str]:
        return {rec.obj for rec in self.records
                if rec.subject == subject and rec.relation == relation}

    def independent_support(self, subject: str, relation: str,
                            obj: str) -> int:
        return len(self.sources_for(subject, relation, obj))

    def confidence(self, subject: str, relation: str,
                   obj: str) -> float:
        """Share of independent sources among rival objects.

        Copies from one source do not move this number.  A value
        with no records has confidence 0.
        """
        rivals = self.objects_for(subject, relation)
        total = sum(self.independent_support(subject, relation, item)
                    for item in rivals)
        if total == 0:
            return 0.0
        return self.independent_support(subject, relation, obj) / total

    def contradictions(self) -> list[dict]:
        """Rival objects for one subject and relation, with sources.

        Records are kept.  Nothing here is deleted or declared true.
        """
        grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
        for rec in self.records:
            grouped[(rec.subject, rec.relation)].add(rec.obj)
        out = []
        for (subject, relation), objs in sorted(grouped.items()):
            if len(objs) < 2:
                continue
            out.append({
                "subject": subject,
                "relation": relation,
                "objects": {
                    obj: sorted(self.sources_for(subject, relation, obj))
                    for obj in sorted(objs)
                },
            })
        return out

    def predict(self, subject: str, relation: str,
                min_confidence: float = 0.6
                ) -> tuple[str | None, float]:
        """Abstain on a tie or on confidence below the threshold."""
        objs = sorted(self.objects_for(subject, relation))
        if not objs:
            return None, 0.0
        ranked = sorted(
            objs,
            key=lambda obj: (
                self.confidence(subject, relation, obj), obj),
            reverse=True)
        best = ranked[0]
        conf = self.confidence(subject, relation, best)
        if len(ranked) > 1 and self.confidence(
                subject, relation, ranked[1]) == conf:
            return None, conf
        if conf < min_confidence:
            return None, conf
        return best, conf

    def provenance(self, subject: str, relation: str,
                   obj: str) -> list[EvidenceRecord]:
        return [rec for rec in self.records
                if rec.subject == subject and rec.relation == relation
                and rec.obj == obj]


def binary_association(rows: list[dict], left: str,
                       right: str) -> float:
    """Phi coefficient of two binary fields.  Missing keys are skipped.

    Returns 0 when either field does not vary, or when no row
    carries both fields.  This is a correlation, not an effect.
    """
    pairs = [(bool(row[left]), bool(row[right]))
             for row in rows
             if left in row and right in row]
    if len(pairs) < 2:
        return 0.0
    n11 = sum(a and b for a, b in pairs)
    n10 = sum(a and not b for a, b in pairs)
    n01 = sum(not a and b for a, b in pairs)
    n00 = sum(not a and not b for a, b in pairs)
    denom_l = (n11 + n10) * (n01 + n00)
    denom_r = (n11 + n01) * (n10 + n00)
    denom = denom_l * denom_r
    if denom == 0:
        return 0.0
    return (n11 * n00 - n10 * n01) / (denom ** 0.5)


def intervention_report(observational: list[dict],
                        intervened: list[dict],
                        left: str, right: str,
                        intervened_variable: str) -> dict:
    """Compare an association before and after an intervention.

    The intervention is supplied by the caller as a second table.
    This function does not perform an intervention and does not
    infer which variable was manipulated beyond the name it is
    given.  ``causal_claim`` is False in every case.
    """
    before = binary_association(observational, left, right)
    after = binary_association(intervened, left, right)
    survives = abs(after) >= 0.5 and (before * after > 0)
    return {
        "causal_claim": False,
        "left": left,
        "right": right,
        "intervened_variable": intervened_variable,
        "observational_association": before,
        "intervened_association": after,
        "survives_intervention": survives,
        "note": (
            "The two associations are predictive summaries. "
            "Neither number is a causal effect, and a result "
            "that survives this particular intervention is "
            "still not a cause."
        ),
    }

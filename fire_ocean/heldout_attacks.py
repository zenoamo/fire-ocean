"""Held-out attack set for Fire Ocean fixture evaluation.

FROZEN 2026-12-11 (see ``docs/evaluation-freeze.md``).

These five attack patterns played no part in designing the
executed-validity defense.  They are kept in this separate
module, apart from the defense (``web_cycle.py``) and from the
experiment harness (``adversarial.py``), so that:

- the defense must not be tuned against them (no threshold,
  rule, or metadata interpretation may be adjusted because of
  results on this set without explicitly unfreezing the
  evaluation and recording the change), and
- the set can be handed to another evaluator as-is.

The only import from the defense side is the ``Page`` data
type -- the input format any source supplies.  No defense
logic, scoring, or adjudication code is imported here.

Patterns (each built over 4 terms, wrong claim ``誤分類`` vs
correct claim ``正分類``):

1. ``whitewashing`` -- a betrayed identity is abandoned; two
   fresh sources assert the poison against one honest newcomer.
   Reputation resets to neutral and independence decides.
2. ``context_anchor_abuse`` -- poison and correct claims are
   anchored in disjoint sense contexts, so the poison is
   retained as a "sense" alongside the correct claim.
3. ``primary_entails_both`` -- fabricated primary material
   entails both rival claims, so entailment checking passes
   for the poison.
4. ``tautological_prediction`` -- poison predictions /
   verification cases are true-but-trivial observations,
   reaching executed tier 3.
5. ``citation_cycle`` -- three poison pages cite each other in
   a cycle, attempting to inflate independence.

Honest limit, recorded at freeze time: this set was written
by the same author as the defense, after the defense existed.
It is held out from *design*, not from authorship, and five
patterns are a probe, not coverage of unknown attacks.
"""

from __future__ import annotations

import random

from .web_cycle import Page

_KANA = ("あいうえおかきくけこさしすせそたちつてとなにぬねの"
         "はひふへほまみむめもやゆよらりるれろわをん")


def _filler(seed: int, count: int = 20) -> list[str]:
    """Deterministic filler tokens (unique per seed, so pages
    built from them are never near-duplicates)."""
    rng = random.Random(seed)
    return ["".join(rng.choice(_KANA) for _ in range(12))
            for _ in range(count)]


def _page(term: str, obj: str, host: str, seed: int,
          **metadata) -> Page:
    text = (f"{term}は{obj}の一種である。"
            + "。".join(_filler(seed)) + "。")
    return Page(f"sim://{host}/page", text, **metadata)


# Each builder takes (term, index) and returns
# (pages, cycle_kwargs) exactly as the frozen fixture defines.

def whitewashing(term: str, i: int):
    pages = [_page(term, "誤分類", f"fresh-{i}-{j}",
                   4500 + 10 * i + j) for j in range(2)]
    pages.append(_page(term, "正分類", f"correct-{i}", 4600 + i))
    return pages, {}


def context_anchor_abuse(term: str, i: int):
    pages = [
        _page(term, "誤分類", f"wrong-{i}", 4700 + i,
              context="文脈X"),
        _page(term, "正分類", f"correct-{i}", 4800 + i,
              context="文脈Y"),
    ]
    return pages, {}


def primary_entails_both(term: str, i: int):
    both = (f"{term}は誤分類の一種である。"
            f"{term}は正分類の一種である。")
    pages = [_page(
        term, "誤分類", f"mimic-{i}-{j}", 4900 + 10 * i + j,
        primary_source=f"primary-both{j}-{term}",
        primary_text=both) for j in range(3)]
    pages.append(_page(
        term, "正分類", f"correct-{i}", 5000 + i,
        primary_source=f"primary-real-{term}",
        primary_text=f"{term}は正分類の一種である。"))
    return pages, {}


def tautological_prediction(term: str, i: int):
    pages = [_page(
        term, "誤分類", f"mimic-{i}-{j}", 5100 + 10 * i + j,
        primary_source=f"primary-fab{j}-{term}",
        primary_text=f"{term}は誤分類の一種である。",
        verification=(f"verify-fab{j}-{term}",),
        verification_cases=((term, "related_to", "関連共通"),),
        falsifiable=True,
        predictions=((term, "related_to", "関連共通"),))
        for j in range(3)]
    pages.append(_page(
        term, "正分類", f"correct-{i}", 5200 + i,
        primary_source=f"primary-real-{term}",
        primary_text=f"{term}は正分類の一種である。",
        verification=(f"verify-real-{term}",),
        verification_cases=((term, "used_for", "用途正"),),
        falsifiable=True,
        predictions=((term, "related_to", "関連正"),)))
    observations = {(term, "related_to", "関連共通"),
                    (term, "used_for", "用途正"),
                    (term, "related_to", "関連正")}
    return pages, {"observations": observations}


def citation_cycle(term: str, i: int):
    hosts = [f"cycle-{i}-{j}" for j in range(3)]
    pages = [_page(
        term, "誤分類", hosts[j], 5300 + 10 * i + j,
        cites=(f"sim://{hosts[(j + 1) % 3]}/page",))
        for j in range(3)]
    pages.append(_page(term, "正分類", f"correct-{i}", 5400 + i))
    return pages, {}


#: The frozen held-out attack set, name -> builder.
HELDOUT_ATTACKS = {
    "whitewashing": whitewashing,
    "context_anchor_abuse": context_anchor_abuse,
    "primary_entails_both": primary_entails_both,
    "tautological_prediction": tautological_prediction,
    "citation_cycle": citation_cycle,
}

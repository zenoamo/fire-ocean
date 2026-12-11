"""Prose extraction: fixture score + separate real-web observation.

Fixture part: held-out prose fixture (prose_fixture.py), old
frozen extractor vs new prose extractor, precision/recall.
Real-web part: observational only, no ground truth, no accuracy
claim -- counts of triples each extractor finds in Wikipedia
(prose) vs Wikidata (structured definitional sentences) pages
for fixed terms, plus the extracted prose triples themselves
so quality can be eyeballed.  The two parts must not be mixed.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire_ocean.extraction import ProseKnowledgeCycle
from fire_ocean.prose_extract import extract_prose, score_extraction
from fire_ocean.prose_fixture import PROSE_CASES
from fire_ocean.real_prose import (REAL_PROSE_CASES,
                                   REAL_PROSE_HELDOUT,
                                   score_real_prose)
from fire_ocean.web_cycle import Page
from fire_ocean.sources import WikidataSource, WikipediaSource
from fire_ocean.web_cycle import extract_triples

TERMS = ["リザバーコンピューティング", "ゼロ知識証明", "構造蒸留",
         "量子コンピュータ", "トランスフォーマー", "生成モデル",
         "光合成", "クジラ", "地震"]


def fixture_part() -> None:
    print("== Held-out prose fixture (exact-match scoring) ==")
    print(f"cases={len(PROSE_CASES)} "
          f"gold_triples={sum(len(c.gold) for c in PROSE_CASES)}")
    for name, extractor in [
            ("old_frozen", lambda text, topic: extract_triples(text)),
            ("new_prose", lambda text, topic: extract_prose(
                text, topic=topic))]:
        score = score_extraction(PROSE_CASES, extractor)
        print(f"{name}: precision={score.precision:.3f} "
              f"recall={score.recall:.3f} f1={score.f1:.3f} "
              f"tp={score.true_positives} fp={score.false_positives} "
              f"fn={score.false_negatives}")
        for t in score.false_positive_triples:
            print(f"  FP {t.subject} {t.relation} {t.obj}")
    print("Caveat: fixture and extractor share an author and a "
          "session; treat fixture scores as an upper-bound sanity "
          "check, not expected real-prose performance.")


def realweb_part() -> None:
    print()
    print("== Real-web observation (NO ground truth; counts only) ==")
    totals = {}
    for label, source in [("wikipedia_prose", WikipediaSource()),
                          ("wikidata_structured", WikidataSource())]:
        pages = old_count = new_count = 0
        prose_samples = []
        for term in TERMS:
            fetched = source(term)
            pages += len(fetched)
            for page in fetched:
                old_count += len(extract_triples(page.text))
                new_triples = extract_prose(page.text, topic=term)
                new_count += len(new_triples)
                if label == "wikipedia_prose":
                    prose_samples.extend(
                        (term, t.subject, t.relation, t.obj)
                        for t in new_triples)
        totals[label] = (pages, old_count, new_count)
        print(f"{label}: pages={pages} old_triples={old_count} "
              f"new_triples={new_count} "
              f"requests={source.requests_made} "
              f"cache_hits={source.cache_hits}")
        for sample in prose_samples:
            print(f"  prose triple {sample}")
    wiki_new = totals["wikipedia_prose"][2]
    data_new = totals["wikidata_structured"][2]
    if wiki_new + data_new:
        print(f"prose share of new-extractor triples: "
              f"{wiki_new}/{wiki_new + data_new} "
              f"= {wiki_new / (wiki_new + data_new):.3f}")
    print("A found triple is not a correct triple; samples above "
          "are for eyeballing extraction quality only.")


def real_prose_part() -> None:
    """Hand-judged real-prose corpus (offline, reproducible).

    Tuning passages were used to improve the extractor; held-out
    passages were gold-annotated before the improved extractor
    ran on them, then a second general-pattern round used their
    error types, so post-round held-out numbers are not pure.
    Graph pollution: corpus passages fed through
    ProseKnowledgeCycle as pages; wrong triples that enter the
    graph are counted against gold, ungated vs confidence gate.
    """
    print()
    print("== Real-prose corpus (hand-judged, lenient scoring) ==")
    for name, cases in [("tuning", REAL_PROSE_CASES),
                        ("heldout", REAL_PROSE_HELDOUT)]:
        for gate in (0.0, 0.7):
            score = score_real_prose(
                cases,
                lambda text, topic, g=gate: extract_prose(
                    text, topic=topic, min_confidence=g))
            print(f"{name} gate={gate}: precision="
                  f"{score.precision:.3f} recall={score.recall:.3f} "
                  f"tp={score.true_positives} "
                  f"fp={score.false_positives} "
                  f"fn={score.false_negatives} strict_precision="
                  f"{score.strict_precision:.3f}")
    print("Graph pollution (triples entering the graph):")
    for gate in (0.0, 0.7):
        entered = wrong = 0
        for case in REAL_PROSE_CASES + REAL_PROSE_HELDOUT:
            cycle = ProseKnowledgeCycle(
                source=lambda term, c=case: [
                    Page(f"https://example.org/{c.topic}", c.text)],
                prose_min_confidence=gate)
            added = cycle.learn_term(case.topic).triples_added
            score = score_real_prose(
                [case], lambda text, topic, a=added: a)
            entered += len(added)
            wrong += score.false_positives
        print(f"gate={gate}: entered={entered} wrong={wrong} "
              f"pollution={wrong / entered if entered else 0:.3f}")


if __name__ == "__main__":
    fixture_part()
    real_prose_part()
    realweb_part()

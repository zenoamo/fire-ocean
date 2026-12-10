"""Stage 7: web knowledge cycle (simulated web, offline, deterministic)."""

from unittest import mock

from fire_ocean.graph import RelationGraph
from fire_ocean.web_cycle import (KnowledgeCycle, Page, extract_triples,
                                  seed_graph, wikipedia_source)

ENCOUNTER = ("「リザバーコンピューティング」と「ゼロ知識証明」と"
             "「構造蒸留」と transformer について調べたい")
CONTEXTS = [
    "リザバーコンピューティングはニューラルネットワークの一種である。",
    "リザバーコンピューティングは時系列予測に使われる。",
    "ゼロ知識証明は暗号技術の一種である。",
    "ゼロ知識証明は認証に使われる。",
    "構造蒸留は知識抽出手法の一種である。",
    "構造蒸留は幻覚検出に使われる。",
    "A transformer is a kind of neural network.",
    "A transformer is used for translation.",
]


def test_extract_triples_japanese_and_english():
    triples = extract_triples(
        "ゼロ知識証明は暗号技術の一種である。"
        "ゼロ知識証明は認証に使われる。"
        "A transformer is a kind of neural network. "
        "A transformer is related to attention. "
        "この文からは抽出できない。")
    got = {(t.subject, t.relation, t.obj) for t in triples}
    assert got == {
        ("ゼロ知識証明", "is_a", "暗号技術"),
        ("ゼロ知識証明", "used_for", "認証"),
        ("transformer", "is_a", "neural network"),
        ("transformer", "related_to", "attention"),
    }


def test_detect_unknown_terms_skips_known_and_fragments():
    cycle = KnowledgeCycle(seed_graph())
    terms = cycle.detect_unknown_terms(ENCOUNTER)
    assert terms == ["リザバーコンピューティング", "ゼロ知識証明",
                     "構造蒸留", "transformer"]
    # Known concepts are not reported as unknown.
    assert cycle.detect_unknown_terms(
        "機械学習とニューラルネットワーク") == []


def test_full_cycle_learns_verifies_and_corrects():
    cycle = KnowledgeCycle(seed_graph())
    report = cycle.run_cycle(ENCOUNTER, CONTEXTS)
    assert len(report.unknown_terms) == 4
    assert all(r.triples_added for r in report.learned)
    assert report.triples_added == 14
    # Misleading pages poison two is_a answers before correction.
    assert report.verification_before.accuracy == 0.75
    assert len(report.corrections) == 2
    removed = {(c.removed.subject, c.removed.obj)
               for c in report.corrections}
    assert removed == {("ゼロ知識証明", "機械学習"),
                       ("構造蒸留", "蒸留酒")}
    assert report.verification_after.accuracy == 1.0
    # Corrected triples are gone from the graph but kept in provenance.
    assert ("ゼロ知識証明", "is_a", "機械学習") not in cycle.graph
    prov = cycle.provenance[("ゼロ知識証明", "is_a", "機械学習")]
    assert prov.status == "removed" and prov.support == 1
    kept = cycle.provenance[("ゼロ知識証明", "is_a", "暗号技術")]
    assert kept.status == "active" and kept.support == 2
    assert kept.confidence > prov.confidence
    # Audit log covers every step of the cycle.
    steps = {e.step for e in cycle.audit_log}
    assert {"encounter", "lookup", "extract+add", "verify",
            "correct"} <= steps


def test_new_terms_attach_to_existing_concepts():
    cycle = KnowledgeCycle(seed_graph())
    report = cycle.learn_term("リザバーコンピューティング")
    assert "ニューラルネットワーク" in report.attached_to
    assert cycle.graph.objects(
        "リザバーコンピューティング", "is_a") == ["ニューラルネットワーク"]


def test_unknown_term_with_no_pages_learns_nothing():
    cycle = KnowledgeCycle(seed_graph())
    report = cycle.learn_term("存在しない用語")
    assert report.pages_fetched == 0
    assert report.triples_added == []


def test_contradiction_with_preexisting_graph_is_corrected():
    graph = RelationGraph()
    graph.add_triple("X", "is_a", "正しい分類")
    source = lambda term: [Page("sim://bad", "Xは間違った分類の一種である。"),
                           Page("sim://bad2", "Xは間違った分類の一種である。")]
    cycle = KnowledgeCycle(graph, source=source)
    cycle.learn_term("X")
    corrections = cycle.correct_contradictions()
    assert len(corrections) == 1
    assert corrections[0].removed.obj == "間違った分類"
    assert graph.objects("X", "is_a") == ["正しい分類"]


def test_is_a_ancestor_is_not_a_contradiction():
    # ニューラルネットワーク is_a 機械学習 is_a 人工知能: learning a
    # second, ancestor is_a object must not trigger correction.
    graph = seed_graph()
    source = lambda term: [Page(
        "sim://x", "ニューラルネットワークは人工知能の一種である。")]
    cycle = KnowledgeCycle(graph, source=source)
    cycle.learn_term("ニューラルネットワーク")
    assert cycle.correct_contradictions() == []


def test_broken_source_and_offline_fetcher_fail_gracefully():
    def broken(term):
        raise RuntimeError("network down")
    cycle = KnowledgeCycle(seed_graph(), source=broken)
    report = cycle.learn_term("ゼロ知識証明")
    assert report.pages_fetched == 0 and report.triples_added == []
    with mock.patch("fire_ocean.web_cycle.urllib.request.urlopen",
                    side_effect=OSError("offline")):
        assert wikipedia_source("ゼロ知識証明") == []

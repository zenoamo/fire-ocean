"""Web layer: browser session, real-source adapters, stage 7 knowledge cycle, real-web observation separation, prose extraction.

Consolidated 2026-12-11 from: test_browser.py, test_sources.py, test_stage7.py, test_realweb.py, test_prose_extract.py.
Test bodies are unchanged; section banners mark the original files.
"""


# --- formerly test_browser.py: Fire Ocean Browser session logic (offline, fixture source injected). ---

from fire_ocean.browser import BrowserSession
from fire_ocean.web_cycle import simulated_web_source


def _session():
    return BrowserSession(source=simulated_web_source,
                          source_label="simulated fixture [test]",
                          allow_fixture_fallback=False)


def test_human_and_agent_share_search_history():
    session = _session()
    human = session.human_search("ゼロ知識証明")
    agent = session.agent_search("構造蒸留")
    assert human.results and agent.results
    history = session.state()["history"]
    assert [(h["who"], h["query"]) for h in history] == [
        ("human", "ゼロ知識証明"), ("agent", "構造蒸留")]


def test_provenance_records_who_found_it():
    session = _session()
    session.human_learn("ゼロ知識証明")
    session.agent_learn("構造蒸留")
    prov = session.cycle.provenance
    assert prov[("ゼロ知識証明", "is_a", "暗号技術")].contributors == ["human"]
    assert prov[("構造蒸留", "is_a", "知識抽出手法")].contributors == ["agent"]
    stats = session.state()["source_stats"]
    assert stats  # source monoculture is visible in provenance stats


def test_human_correction_overrides_agent_triple():
    session = _session()
    session.agent_learn("ゼロ知識証明")
    assert "機械学習" in session.cycle.graph.objects("ゼロ知識証明", "is_a")
    session.human_mark_wrong("ゼロ知識証明", "is_a", "機械学習")
    assert "機械学習" not in session.cycle.graph.objects(
        "ゼロ知識証明", "is_a")
    # Blocked: re-learning from the web does not resurrect it.
    session.agent_learn("ゼロ知識証明")
    assert "機械学習" not in session.cycle.graph.objects(
        "ゼロ知識証明", "is_a")


def test_human_teach_outranks_web_in_correction():
    session = _session()
    session.agent_learn("構造蒸留")  # web says is_a 知識抽出手法 (support 2)
    session.human_teach("構造蒸留", "is_a", "幻覚対策")
    session.cycle.correct_contradictions()
    assert session.cycle.graph.objects("構造蒸留", "is_a") == ["幻覚対策"]


def test_agent_surfaces_unknown_terms_and_audit_log():
    session = _session()
    result = session.agent_encounter(
        "「ゼロ知識証明」と「構造蒸留」について調べたい")
    assert result["unknown_terms"] == ["ゼロ知識証明", "構造蒸留"]
    assert len(result["corrections"]) == 2
    steps = {e["step"] for e in session.state()["audit_log"]}
    assert {"encounter", "browser-search", "correct"} <= steps


def test_fixture_fallback_is_labeled():
    session = BrowserSession(source=lambda term: [],
                             source_label="real source [test]")
    record = session.human_search("ゼロ知識証明")
    assert record.results  # fixture knew it
    assert "FALLBACK" in record.source_label


# --- formerly test_sources.py: Real-source adapters, tested offline with fake openers / local files. ---

import io
import json
import tempfile
from urllib.parse import urlsplit
from pathlib import Path

from fire_ocean.sources import (LocalCorpusSource, MultiSource,
                                WikidataSource, WikipediaSource,
                                WiktionarySource, bulk_ingest, clean_text,
                                fetch_url_text)
from fire_ocean.web_cycle import KnowledgeCycle, Page, seed_graph


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _opener(payloads):
    """Fake urlopen dispatching on URL substrings; counts calls."""
    calls = []

    def open_url(request, timeout=None):
        url = request.full_url
        calls.append(url)
        for needle, payload in payloads.items():
            if needle in url:
                body = payload if isinstance(payload, bytes) else \
                    json.dumps(payload).encode()
                return _Response(body)
        raise OSError(f"unexpected URL {url}")

    open_url.calls = calls
    return open_url


def test_clean_text_strips_wikitext_markup():
    assert clean_text("[[機械学習|ML]]は{{要出典}}[[人工知能]]の一種である"
                      "<ref>出典</ref>") == "MLは人工知能の一種である"
    assert clean_text("== 概要 ==\n'''太字'''") == "概要\n太字"


def test_wikipedia_source_search_extract_cache_and_offline():
    opener = _opener({
        "list=search": {"query": {"search": [{"title": "ゼロ知識証明"}]}},
        "prop=extracts": {"query": {"pages": {"1": {
            "title": "ゼロ知識証明",
            "extract": "ゼロ知識証明は[[暗号技術]]の一種である。"}}}},
    })
    with tempfile.TemporaryDirectory() as tmp:
        source = WikipediaSource(cache_dir=Path(tmp), min_interval=0,
                                 opener=opener)
        pages = source("ゼロ知識証明")
        assert len(pages) == 1
        assert pages[0].text == "ゼロ知識証明は暗号技術の一種である。"
        assert urlsplit(pages[0].source).hostname == "ja.wikipedia.org"
        calls = len(opener.calls)
        source("ゼロ知識証明")  # second time: cache, no new requests
        assert len(opener.calls) == calls
        assert source.cache_hits >= 2
    offline = WikipediaSource(
        cache_dir=Path(tempfile.mkdtemp()), min_interval=0,
        opener=lambda req, timeout=None: (_ for _ in ()).throw(OSError()))
    assert offline("ゼロ知識証明") == []


def test_wikidata_relations_normalized_to_graph_vocabulary():
    opener = _opener({
        "wbsearchentities": {"search": [{"id": "Q1"}]},
        "ids=Q1": {"entities": {"Q1": {"claims": {
            "P31": [{"mainsnak": {"datavalue": {"value": {"id": "Q2"}}}}],
            "P366": [{"mainsnak": {"datavalue": {"value": {"id": "Q3"}}}}],
        }}}},
        "ids=Q2": {"entities": {
            "Q2": {"labels": {"ja": {"value": "暗号技術"}}},
            "Q3": {"labels": {"ja": {"value": "認証"}}}}},
    })
    source = WikidataSource(cache_dir=Path(tempfile.mkdtemp()),
                            min_interval=0, opener=opener)
    pages = source("ゼロ知識証明")
    assert len(pages) == 1
    assert "ゼロ知識証明は暗号技術の一種である。" in pages[0].text
    assert "ゼロ知識証明は認証に使われる。" in pages[0].text
    assert urlsplit(pages[0].source).hostname == "www.wikidata.org"


def test_wiktionary_and_url_fetcher_and_multisource():
    opener = _opener({"wiktionary": {"query": {"pages": {"1": {
        "extract": "蒸留は[[液体]]を分離する方法である。"}}}}})
    wiktionary = WiktionarySource(cache_dir=Path(tempfile.mkdtemp()),
                                  min_interval=0, opener=opener)
    assert wiktionary("蒸留")[0].text == "蒸留は液体を分離する方法である。"
    page = fetch_url_text(
        "https://example.com/x",
        opener=lambda req, timeout=None: _Response(
            "<html><script>evil()</script><body>"
            "<p>XはYの一種である。</p></body></html>".encode()))
    assert page.text == "XはYの一種である。"
    multi = MultiSource([("a", lambda t: [Page("https://a.example", "x")]),
                         ("broken", lambda t: 1 / 0),
                         ("b", lambda t: [Page("https://b.example", "y")])])
    assert [p.source for p in multi("term")] == [
        "https://a.example", "https://b.example"]
    assert "a + broken + b" in multi.label


def test_local_corpus_source_directory_and_jsonl_streaming():
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "用語A.txt").write_text(
            "用語Aは概念の一種である。", encoding="utf-8")
        source = LocalCorpusSource(tmp)
        assert len(source) == 1
        assert source("用語A")[0].text == "用語Aは概念の一種である。"
        assert source("無い用語") == []
        jsonl = Path(tmp, "corpus.jsonl")
        jsonl.write_text(
            json.dumps({"title": "用語B", "text": "用語Bは道具に使われる。"},
                       ensure_ascii=False) + "\n"
            + json.dumps({"title": "用語C", "text": "用語Cは数学と関係する。"},
                         ensure_ascii=False) + "\n",
            encoding="utf-8")
        source = LocalCorpusSource(jsonl)
        assert source.titles() == ["用語B", "用語C"]
        assert source("用語C")[0].text == "用語Cは数学と関係する。"


def test_bulk_ingest_reports_scale():
    cycle = KnowledgeCycle(seed_graph())
    report = bulk_ingest(cycle, ["ゼロ知識証明", "構造蒸留", "未知の用語"])
    assert report.terms_processed == 3
    assert report.terms_learned == 2
    assert report.triples_added == 8
    assert report.contradictions_corrected == 2
    assert report.elapsed_seconds >= 0


def test_google_cse_unconfigured_reports_unavailable(monkeypatch=None):
    import os
    saved = {k: os.environ.pop(k, None)
             for k in ("GOOGLE_CSE_API_KEY", "GOOGLE_CSE_CX")}
    try:
        from fire_ocean.sources import GoogleCSESource
        source = GoogleCSESource()
        assert not source.available
        assert "unavailable" in source.status
        assert "GOOGLE_CSE_API_KEY" in source.status
        assert source("ゼロ知識証明") == []
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_google_cse_configured_parses_results():
    from fire_ocean.sources import GoogleCSESource
    opener = _opener({"customsearch": {"items": [
        {"title": "ゼロ知識証明とは",
         "snippet": "ゼロ知識証明は暗号技術の一種である。",
         "link": "https://example.com/zk"}]}})
    source = GoogleCSESource(api_key="test-key", cx="test-cx",
                             opener=opener)
    assert source.available
    pages = source("ゼロ知識証明")
    assert pages[0].source == "https://example.com/zk"
    assert "暗号技術の一種" in pages[0].text
    assert "key=test-key" in opener.calls[0]


def test_duckduckgo_fallback_parses_and_caches():
    from fire_ocean.sources import DuckDuckGoSource
    raw = (b"<a href='//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fzk' "
           b"class='result-link'>ZK</a><td class='result-snippet'>"
           b'\xe3\x82\xbc\xe3\x83\xad\xe7\x9f\xa5\xe8\xad\x98\xe8\xa8\xbc'
           b'\xe6\x98\x8e\xe3\x81\xaf\xe6\x9a\x97\xe5\x8f\xb7\xe6\x8a\x80'
           b'\xe8\xa1\x93\xe3\x81\xae\xe4\xb8\x80\xe7\xa8\xae\xe3\x81\xa7'
           b'\xe3\x81\x82\xe3\x82\x8b\xe3\x80\x82</td>')
    opener = _opener({"duckduckgo": raw})
    with tempfile.TemporaryDirectory() as tmp:
        source = DuckDuckGoSource(cache_dir=Path(tmp), min_interval=0,
                                  opener=opener)
        assert "fallback" in source.status
        pages = source("ゼロ知識証明")
        assert pages[0].source == "https://example.com/zk"
        assert "暗号技術の一種" in pages[0].text
        source("ゼロ知識証明")
        assert len(opener.calls) == 1 and source.cache_hits == 1


# --- formerly test_stage7.py: Stage 7: web knowledge cycle (simulated web, offline, deterministic). ---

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


# --- formerly test_realweb.py: Real-web observational evaluation: separation guarantees. ---

import dataclasses
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.realweb import (RealWebObservation,
                                format_realweb_observation,
                                run_realweb_observation)
from fire_ocean.web_cycle import Page


def _fake_source(term):
    return [Page(f"https://example.org/{term}",
                 f"{term}は分類Aの一種である。"),
            Page(f"https://other.example.net/{term}",
                 f"{term}は分類Bの一種である。")]


def test_observational_counts_with_fake_source():
    observation = run_realweb_observation(["用語A", "用語B"],
                                          source=_fake_source)
    assert observation.terms_processed == 2
    assert observation.terms_with_pages == 2
    assert observation.pages_fetched == 4
    assert observation.triples_added == 4
    # is_a single-valued at equal effective support: both claims
    # of each pair are withdrawn as contested (abstention), so
    # every added triple is flagged and none survives.
    assert observation.contradictions_flagged == 4
    assert observation.triples_surviving == 0
    assert observation.source_breakdown_added == {
        "example.org": 2, "other.example.net": 2}
    assert sum(observation.source_breakdown_surviving.values()) == 0


def test_no_verdict_or_accuracy_fields():
    field_names = {f.name for f in dataclasses.fields(RealWebObservation)}
    assert not field_names & {"passed", "verdict", "accuracy",
                              "threshold", "score"}
    text = format_realweb_observation(
        run_realweb_observation(["用語A"], source=_fake_source))
    assert "NO ground truth" in text
    assert "Overall" not in text


def test_realweb_module_does_not_import_fixture_evaluation():
    path = os.path.join(os.path.dirname(__file__), "..",
                        "fire_ocean", "realweb.py")
    with open(path, encoding="utf-8") as fh:
        source_text = fh.read()
    assert "from .evaluate" not in source_text
    assert "from .adversarial" not in source_text
    assert "import evaluate" not in source_text
    assert "import adversarial" not in source_text


# --- formerly test_prose_extract.py: Prose extractor tests: fixture score, polarity/modality, guards. ---

from fire_ocean.prose_extract import (extract_prose,
                                      extract_prose_claims,
                                      score_extraction)
from fire_ocean.prose_fixture import PROSE_CASES
from fire_ocean.web_cycle import extract_triples


def test_new_extractor_beats_frozen_on_prose_fixture():
    old = score_extraction(PROSE_CASES,
                           lambda text, topic: extract_triples(text))
    new = score_extraction(
        PROSE_CASES,
        lambda text, topic: extract_prose(text, topic=topic))
    # The frozen extractor only knows definitional templates.
    assert old.recall < 0.2
    assert new.recall > old.recall
    assert new.precision >= old.precision
    assert new.f1 > old.f1


def test_negation_is_reported_not_asserted():
    claims = extract_prose_claims("クジラは魚類ではない。")
    assert claims and claims[0].polarity == -1
    assert extract_prose("クジラは魚類ではない。") == []
    claims = extract_prose_claims("A whale is not a fish.")
    assert claims and claims[0].polarity == -1
    assert extract_prose("A whale is not a fish.") == []


def test_hedging_is_reported_not_asserted():
    claims = extract_prose_claims("この物質はがんを引き起こす可能性がある。")
    assert claims and claims[0].modality == "hedged"
    assert extract_prose("この物質はがんを引き起こす可能性がある。") == []
    claims = extract_prose_claims("The drug may cause nausea.")
    assert claims and claims[0].modality == "hedged"
    assert extract_prose("The drug may cause nausea.") == []


def test_omitted_subject_uses_topic_and_carryover():
    triples = extract_prose("哺乳類に分類される。海に生息する。",
                            topic="クジラ")
    assert [(t.subject, t.relation, t.obj) for t in triples] == [
        ("クジラ", "is_a", "哺乳類"),
        ("クジラ", "located_in", "海"),
    ]
    triples = extract_prose("パンダは哺乳類に分類され、中国に生息する。")
    assert [(t.subject, t.relation, t.obj) for t in triples] == [
        ("パンダ", "is_a", "哺乳類"),
        ("パンダ", "located_in", "中国"),
    ]


def test_precision_guards():
    # Adjective predicate, question, pronoun subject: no is_a fact.
    assert extract_prose("この部屋は静かである。") == []
    assert extract_prose("クジラは哺乳類ですか。") == []
    assert extract_prose("彼女は研究者である。") == []
    assert extract_prose("She is a doctor.") == []
    assert extract_prose("The museum is open on Sundays.") == []
    assert extract_prose("This bridge was built in 1937.") == []

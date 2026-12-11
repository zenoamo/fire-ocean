"""Fire Ocean: RCS relation graph over a reversible reservoir substrate."""

from .cycle import FireOceanAgent, RelationalWorld
from .dialogue import DialogueAgent
from .encoding import HashEmbedder
from .evolve import AgentConfig, evolve
from .graph import Explanation, RelationGraph, Triple
from .model import FireOcean
from .reservoir import ReversibleChaosReservoir, RidgeReadout
from .stage2 import (RLSReadout, kmeans, purity_score,
                     uncertainty_entropy, uncertainty_margin)
from .adversarial import (AdversarialResult, format_adversarial,
                          run_adversarial)
from .browser import BrowserSession
from .evaluate import (CriterionResult, Scorecard, evaluate_stage7,
                       format_scorecard)
from .realweb import (RealWebObservation, format_realweb_observation,
                      run_realweb_observation)
from .sources import (DuckDuckGoSource, GoogleCSESource, LocalCorpusSource,
                      MultiSource, WikidataSource, WikipediaSource,
                      WiktionarySource, available_sources, bulk_ingest,
                      clean_text, default_browser_source, fetch_url_text)
from .web_cycle import (ClaimAxes, ClaimEvidence, KnowledgeCycle,
                        Page, cluster_sources,
                        extract_triples,
                        seed_graph, simulated_web_source,
                        text_similarity, wikipedia_source)

__all__ = [
    "AdversarialResult", "format_adversarial", "run_adversarial",
    "RealWebObservation", "format_realweb_observation",
    "run_realweb_observation",
    "AgentConfig", "BrowserSession", "CriterionResult", "DialogueAgent",
    "Scorecard", "evaluate_stage7", "format_scorecard",
    "DuckDuckGoSource", "GoogleCSESource", "LocalCorpusSource",
    "MultiSource", "WikidataSource", "WikipediaSource",
    "WiktionarySource", "available_sources", "bulk_ingest",
    "clean_text", "default_browser_source", "fetch_url_text", "FireOcean", "FireOceanAgent",
    "ClaimAxes", "ClaimEvidence", "Explanation", "HashEmbedder",
    "KnowledgeCycle", "Page", "cluster_sources",
    "RLSReadout", "RelationalWorld",
    "evolve", "extract_triples", "seed_graph", "simulated_web_source",
    "text_similarity", "wikipedia_source",
    "RelationGraph", "ReversibleChaosReservoir", "RidgeReadout",
    "Triple", "kmeans", "purity_score", "uncertainty_entropy",
    "uncertainty_margin",
]

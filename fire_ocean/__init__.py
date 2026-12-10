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
from .browser import BrowserSession
from .sources import (DuckDuckGoSource, GoogleCSESource, LocalCorpusSource,
                      MultiSource, WikidataSource, WikipediaSource,
                      WiktionarySource, available_sources, bulk_ingest,
                      clean_text, default_browser_source, fetch_url_text)
from .web_cycle import (KnowledgeCycle, Page, extract_triples,
                        seed_graph, simulated_web_source,
                        wikipedia_source)

__all__ = [
    "AgentConfig", "BrowserSession", "DialogueAgent",
    "DuckDuckGoSource", "GoogleCSESource", "LocalCorpusSource",
    "MultiSource", "WikidataSource", "WikipediaSource",
    "WiktionarySource", "available_sources", "bulk_ingest",
    "clean_text", "default_browser_source", "fetch_url_text", "FireOcean", "FireOceanAgent",
    "Explanation", "HashEmbedder", "KnowledgeCycle", "Page",
    "RLSReadout", "RelationalWorld",
    "evolve", "extract_triples", "seed_graph", "simulated_web_source",
    "wikipedia_source",
    "RelationGraph", "ReversibleChaosReservoir", "RidgeReadout",
    "Triple", "kmeans", "purity_score", "uncertainty_entropy",
    "uncertainty_margin",
]

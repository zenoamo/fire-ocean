"""Fire Ocean: RCS relation graph over a reversible reservoir substrate."""

__version__ = "0.1.0"

from .cycle import FireOceanAgent, RelationalWorld
from .continual import ContinualLearner, LearningCycleReport
from .discovery import DiscoveryCandidate, DiscoveryQueue
from .learning_eval import EvaluationReport, compare_predictions
from .memory import Episode, EpisodicMemory, MemoryCorruptionError
from .metacognition import EvidenceAssessment, assess_evidence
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
                      canonical_source_identity, clean_text, safe_source_url,
                      default_browser_source, fetch_url_text,
                      validate_public_url, wikipedia_source)
from .generalization import (GeneralizationResult,
                             format_generalization,
                             run_generalization)
from .prose_extract import (ProseClaim, extract_prose,
                            extract_prose_claims, score_extraction)
from .extraction import ProseKnowledgeCycle, extract_combined
from .real_prose import (REAL_PROSE_CASES, REAL_PROSE_HELDOUT,
                         score_real_prose)
from .autonomy import (Partition, Schema, SelfImprovingAgent,
                       TransferResult, assign_entity,
                       block_determinism, discover_partition,
                       entity_similarity, execute_plan,
                       extract_schema, format_autonomy,
                       learn_transitions, peer_predict, plan,
                       run_autonomy, transfer_schema)
from .weakness import (format_weakness, run_weakness)
from .structure_search import (SearchConfig, cross_search,
                               observe_eig, prior_ablation,
                               search_structure)
from .evidence_book import EvidenceBook, intervention_report
from .text_transfer import run_text_transfer
from .autonomy2 import (CompositionSchema, CyclicSchema,
                        NoisyTransferResult, SchemaChoice,
                        SparsePartition,
                        active_sparse_observation, clean_triples,
                        constraint_partition, entity_margins,
                        fit_composition, fit_cyclic,
                        forced_schema_accuracy, format_autonomy2,
                        kmodes_partition, make_tree_world,
                        pairwise_f1, predict_composition,
                        predict_cyclic, run_autonomy2,
                        schema_scores, select_schema,
                        sparse_partition, transfer_noisy)
from .web_cycle import (ClaimAxes, ClaimEvidence, KnowledgeCycle,
                        Page, cluster_sources,
                        extract_triples,
                        seed_graph, simulated_web_source,
                        text_similarity)
from .aegis import (AegisBridge, AegisError, AegisUnavailable,
                    DecisionAttestation, SealedLog,
                    build_attestation, verify_attestation)
from .cinematic import (CinematicExperiment, CinematicMetrics,
                        CinematicState, UltraCinematicPipeline,
                        format_cinematic, run_cinematic_experiment)

__all__ = [
    "ContinualLearner", "LearningCycleReport", "DiscoveryCandidate",
    "DiscoveryQueue", "EvaluationReport", "compare_predictions",
    "Episode", "EpisodicMemory", "MemoryCorruptionError",
    "EvidenceAssessment", "assess_evidence",
    "AdversarialResult", "format_adversarial", "run_adversarial",
    "RealWebObservation", "format_realweb_observation",
    "run_realweb_observation",
    "AgentConfig", "BrowserSession", "CriterionResult", "DialogueAgent",
    "Scorecard", "evaluate_stage7", "format_scorecard",
    "DuckDuckGoSource", "GoogleCSESource", "LocalCorpusSource",
    "MultiSource", "WikidataSource", "WikipediaSource",
    "WiktionarySource", "available_sources", "bulk_ingest",
    "canonical_source_identity", "clean_text", "safe_source_url",
    "default_browser_source", "fetch_url_text",
    "validate_public_url", "FireOcean", "FireOceanAgent",
    "ClaimAxes", "ClaimEvidence", "Explanation", "HashEmbedder",
    "GeneralizationResult", "format_generalization",
    "run_generalization", "ProseClaim", "extract_prose",
    "extract_prose_claims", "score_extraction",
    "ProseKnowledgeCycle", "extract_combined",
    "REAL_PROSE_CASES", "REAL_PROSE_HELDOUT", "score_real_prose",
    "Partition", "Schema", "SelfImprovingAgent", "TransferResult",
    "assign_entity", "block_determinism", "discover_partition",
    "entity_similarity", "execute_plan", "extract_schema",
    "format_autonomy", "learn_transitions", "peer_predict", "plan",
    "run_autonomy", "transfer_schema",
    "CompositionSchema", "CyclicSchema", "NoisyTransferResult",
    "SchemaChoice", "SparsePartition",
    "active_sparse_observation", "clean_triples",
    "constraint_partition", "entity_margins", "fit_composition",
    "fit_cyclic", "forced_schema_accuracy", "format_autonomy2",
    "kmodes_partition", "make_tree_world", "pairwise_f1",
    "predict_composition", "predict_cyclic", "run_autonomy2",
    "schema_scores", "select_schema", "sparse_partition",
    "transfer_noisy",
    "format_weakness", "run_weakness",
    "SearchConfig", "cross_search", "observe_eig", "prior_ablation",
    "search_structure", "EvidenceBook", "intervention_report",
    "run_text_transfer",
    "KnowledgeCycle", "Page", "cluster_sources",
    "RLSReadout", "RelationalWorld",
    "evolve", "extract_triples", "seed_graph", "simulated_web_source",
    "text_similarity", "wikipedia_source",
    "RelationGraph", "ReversibleChaosReservoir", "RidgeReadout",
    "Triple", "kmeans", "purity_score", "uncertainty_entropy",
    "uncertainty_margin",
    "AegisBridge", "AegisError", "AegisUnavailable",
    "DecisionAttestation", "SealedLog",
    "build_attestation", "verify_attestation",
    "CinematicExperiment", "CinematicMetrics", "CinematicState",
    "UltraCinematicPipeline", "format_cinematic",
    "run_cinematic_experiment",
]

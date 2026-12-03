"""Routing types shared by the router, the retrieval engine and the generator: route and intent enums, the router LLM output contract and the routing decision."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.retrieval.cypher_templates import CypherTemplateId


_PREFIX_TYPES: Dict[str, str] = {
    "paper": "Paper",
    "model_family": "ModelFamily",
    "arch_component": "ArchComponent",
    "training_method": "TrainingMethod",
    "inference_technique": "InferenceTechnique",
    "bottleneck": "Bottleneck",
    "hyperparam_metric": "HyperparameterOrMetric",
    "benchmark_dataset": "BenchmarkOrDataset",
}


class RouteType(str, Enum):
    VECTOR_ONLY = "VECTOR_ONLY"
    GRAPH_ONLY = "GRAPH_ONLY"
    HYBRID_PARALLEL = "HYBRID_PARALLEL"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class QueryIntent(str, Enum):
    SINGLE_FACT_DEFINITION = "SINGLE_FACT_DEFINITION"
    LINEAGE_MULTI_HOP = "LINEAGE_MULTI_HOP"
    MODEL_OR_COMPONENT_COMPARISON = "MODEL_OR_COMPONENT_COMPARISON"
    BOTTLENECK_TRACE = "BOTTLENECK_TRACE"
    CORPUS_AGGREGATION = "CORPUS_AGGREGATION"
    UNSTRUCTURED_GRAPH_EXPLORATION = "UNSTRUCTURED_GRAPH_EXPLORATION"
    UNSUPPORTED_DOMAIN = "UNSUPPORTED_DOMAIN"


GRAPH_INTENTS = {
    QueryIntent.LINEAGE_MULTI_HOP, QueryIntent.MODEL_OR_COMPONENT_COMPARISON, QueryIntent.BOTTLENECK_TRACE,
    QueryIntent.CORPUS_AGGREGATION, QueryIntent.UNSTRUCTURED_GRAPH_EXPLORATION,
}


class RouterLLMOutput(BaseModel):
    """Structured output requested from the router model."""

    query_intent: QueryIntent
    route: RouteType
    confidence: float = Field(ge=0.0, le=1.0)
    standalone_query: str
    graph_subquery: Optional[str] = None
    vector_subquery: Optional[str] = None
    extracted_entities: List[str] = Field(default_factory=list)
    mentioned_models: List[str] = Field(default_factory=list)
    cypher_template_id: Optional[CypherTemplateId] = None
    template_params: Dict[str, Any] = Field(default_factory=dict)
    metadata_filters: Dict[str, Any] = Field(default_factory=dict)


class RoutingDecision(BaseModel):
    question: str
    standalone_query: str
    graph_subquery: Optional[str] = None
    vector_subquery: Optional[str] = None
    route: RouteType
    original_route: RouteType
    fallback_triggered: bool = False
    fallback_reasons: List[str] = Field(default_factory=list)
    query_intent: QueryIntent
    confidence: float
    extracted_entities: List[str] = Field(default_factory=list)
    resolved_entity_ids: List[str] = Field(default_factory=list)
    resolved_entities: List[Dict[str, Any]] = Field(default_factory=list)
    entity_links: List[Dict[str, Any]] = Field(default_factory=list)  # query-time Tier 1-3 links beyond the alias scan
    vector_seeded: bool = False
    structural_upgrade: bool = False  # VECTOR_ONLY -> HYBRID_PARALLEL because of bridge/caveat/multi-clause signals
    structural_signals: List[str] = Field(default_factory=list)
    unverified_subjects: List[str] = Field(default_factory=list)  # named subjects absent from the indexed corpus
    mentioned_models: List[str] = Field(default_factory=list)
    subject_gate_checked: bool = False
    subject_gate_source: str = "none"  # "llm_mentioned_models" | "regex_fallback" | "none"
    cascade_template_ids: List[CypherTemplateId] = Field(default_factory=list)  # templates added at retrieval time
    cypher_template_id: Optional[CypherTemplateId] = None
    template_params: Dict[str, Any] = Field(default_factory=dict)
    template_assigned_by: str = "none"  # "llm" | "heuristic_fallback" | "none"
    metadata_filters: Dict[str, Any] = Field(default_factory=dict)
    router_model: str = ""
    latency_ms: float = 0.0
    routing_trace: Dict[str, Any] = Field(default_factory=dict, exclude=True)

"""Tests for the five Phase 5 architectural fixes and the live-mode wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.evaluation.benchmark_runner import load_questions
from src.generation.synthesizer import GroundedAnswerSynthesizer, OfflineGroundedGeneratorLLM, question_clauses
from src.ingestion.offline_demo import build_offline_corpus
from src.retrieval.cypher_templates import CypherTemplateCatalog, CypherTemplateId as T
from src.retrieval.engine import GraphVectorEngine
from src.retrieval.routing_models import QueryIntent, RouterLLMOutput, RouteType as R
from src.retrieval.router import QueryRouter
from src.retrieval.subject_gate import extract_subject_names, unverified_mentioned_models, unverified_subjects

HELDOUT = Path(__file__).resolve().parents[2] / "data" / "benchmark" / "legacy" / "phase5_heldout_questions.json"


@pytest.fixture(scope="module")
def corpus():
    return build_offline_corpus()


@pytest.fixture()
def engine(corpus, tmp_path):
    return GraphVectorEngine(QueryRouter(corpus.resolver, corpus.graph, corpus.vectors, telemetry_path=tmp_path / "t.jsonl"))


# Fix 1: structural routing -------------------------------------------------


def test_false_premise_pair_upgrades_vector_only(engine) -> None:
    d = engine.router.route("How many key-value heads does LLaMA-1 use in its grouped-query attention layers?")
    assert d.original_route == R.VECTOR_ONLY and d.route == R.HYBRID_PARALLEL and d.structural_upgrade
    assert any("false premise" in s for s in d.structural_signals)


def test_directly_linked_single_fact_stays_vector_only(engine) -> None:
    d = engine.router.route("What is the exact RoPE base frequency used by Llama 3?")
    assert d.route == R.VECTOR_ONLY and not d.structural_upgrade


def test_implicit_bridge_phrase_upgrades(engine) -> None:
    d = engine.router.route("How many parameters does the predecessor of DeepSeek-V3 have?")
    assert d.route == R.HYBRID_PARALLEL and any("bridge" in s for s in d.structural_signals)


def test_natural_aggregation_phrasing_selects_t5_with_filters(engine) -> None:
    d = engine.router.route("Which architectural components show up in more than one model family in this corpus?")
    assert d.cypher_template_id == T.T5_CORPUS_AGGREGATION and d.template_params["min_sources"] == 2
    d2 = engine.router.route("Which methods in the corpus build on or modify rotary position embeddings?")
    assert d2.template_params["relation_type"] == "EXTENDS" and d2.template_params["anchor_entity_id"] == "arch_component::rope"


def test_t5_anchor_is_transitive_and_direction_preserving(corpus) -> None:
    cat = CypherTemplateCatalog()
    up = cat.run(corpus.graph, T.T5_CORPUS_AGGREGATION, {"relation_type": "EXTENDS", "anchor_entity_id": "arch_component::multi_head_attention"})
    assert {p[0]["source"] for p in up.paths} >= {"arch_component::grouped_query_attention", "arch_component::multi_head_latent_attention"}
    down = cat.run(corpus.graph, T.T5_CORPUS_AGGREGATION, {"relation_type": "ADOPTS_COMPONENT", "anchor_entity_id": "model_family::deepseek_v3"})
    assert {p[0]["source"] for p in down.paths} == {"model_family::deepseek_v3"}


# Fix 2: vector channel always on + cascade ---------------------------------


def test_graph_only_route_still_runs_vector_channel(engine) -> None:
    r = engine.retrieve("Which techniques mitigate the KV cache bottleneck?")
    assert r.decision.route == R.GRAPH_ONLY and r.vector_chunks


def test_weak_template_cascades_to_t6_and_transformer_seeds_mha(engine) -> None:
    q = ("Trace the design ancestry of the attention in DeepSeek's 671B-parameter MoE model back to the "
         "original Transformer's mechanism, naming each intermediate step.")
    r = engine.retrieve(q)
    d = r.decision
    assert "arch_component::multi_head_attention" in d.resolved_entity_ids
    assert d.cypher_template_id == T.T1_COMPONENT_LINEAGE and T.T6_DYNAMIC_SUBGRAPH_FALLBACK in d.cascade_template_ids
    nodes = {n for p in r.template_result.paths for h in p for n in (h["source"], h["target"])}
    assert {"arch_component::grouped_query_attention", "arch_component::multi_head_latent_attention"} <= nodes


def test_t3_traverses_requires_to_reach_bottleneck(corpus) -> None:
    res = CypherTemplateCatalog().run(corpus.graph, T.T3_BOTTLENECK_SOLVERS, {"bottleneck_id": "model_family::deepseek_r1"})
    chains = [[h["relation_type"] for h in p] for p in res.paths]
    assert ["REQUIRES", "ADOPTS_COMPONENT", "MITIGATES"] in chains


# Fix 3: per-hop stratified supporting chunks -------------------------------


def test_stratified_selection_covers_every_hop_of_the_top_path(engine) -> None:
    r = engine.retrieve("Which bottleneck does the component adopted by DeepSeek-V3 mitigate?")
    top = r.template_result.paths[0]
    hop_chunks = [set(h["source_chunk_ids"]) for h in top]
    picked = {c.chunk_id for c in r.supporting_chunks}
    assert len(top) >= 2 and all(hc & picked for hc in hop_chunks)


# Fix 4: score-ranked, clause-covering generator ----------------------------


def test_generator_keeps_third_relevant_sentence_of_one_passage(engine, corpus) -> None:
    q = "By what factor are attention logits scaled in the original Transformer, and what goes wrong without that scaling?"
    a = GroundedAnswerSynthesizer(OfflineGroundedGeneratorLLM(), corpus.vectors).synthesize(q, engine.retrieve(q))
    assert "1/sqrt(d_k)" in a.answer and "small gradients" in a.answer and a.final_validation.valid


def test_question_clauses() -> None:
    assert question_clauses("Which activation did LLaMA use, and how many KV groups does it use?") == [
        "Which activation did LLaMA use", "how many KV groups does it use"]


# Fix 5: subject-entity verification gate -----------------------------------


def test_subject_name_extraction() -> None:
    assert extract_subject_names("How does Mixtral 8x22B route tokens?") == ["Mixtral 8x22B", "Mixtral"]
    assert extract_subject_names("What context length does Gemini 1.5 Pro support?") == ["Gemini 1.5", "Gemini"]
    assert extract_subject_names("BLEU on WMT 2014 for Llama 3 8B") == ["Llama 3"]
    assert extract_subject_names("Meta's 2024 herd and DeepMind's recipe") == []


def test_gate_refuses_only_unindexed_subjects(corpus, engine) -> None:
    assert unverified_subjects("How many parameters does GPT-4 have?", corpus.vectors) == ["GPT 4"]
    assert unverified_subjects("How many parameters does GPT-3 have?", corpus.vectors) == []
    d = engine.router.route("How many parameters does GPT-4 have?")
    assert d.route == R.OUT_OF_SCOPE and d.unverified_subjects == ["GPT 4"]
    r = engine.retrieve("How many parameters does GPT-4 have?")
    a = GroundedAnswerSynthesizer(OfflineGroundedGeneratorLLM(), corpus.vectors).synthesize(r.decision.question, r)
    assert a.refused and "GPT 4" in a.answer and not a.citations


def test_gate_never_refuses_an_answerable_benchmark_question(corpus) -> None:
    questions = load_questions() + load_questions(HELDOUT)
    refused = [q.id for q in questions if q.answerable and unverified_subjects(q.question, corpus.vectors)]
    assert refused == []


def test_pgvector_text_exists_binds_pattern() -> None:
    from src.stores.pgvector_store import PgVectorStore

    log = []

    class Cur:
        description = None
        def __enter__(self): return self
        def __exit__(self, *a): return None
        def execute(self, sql, params=None): log.append((sql, params))
        def fetchall(self): return []

    class Conn:
        def transaction(self):
            class Tx:
                def __enter__(s): return s
                def __exit__(s, *a): return None
            return Tx()
        def cursor(self): return Cur()

    evil = "gpt 4'); drop table chunks; --"
    assert PgVectorStore(connection=Conn()).text_exists(evil) is False
    sql, params = log[0]
    assert evil not in sql and "%(pat)s" in sql and r"drop\ table" in params["pat"]


def test_subject_gate_extracts_extended_external_models(corpus) -> None:
    assert extract_subject_names("How does GPT-4o handle multimodal tokens?") == ["GPT 4o"]
    assert extract_subject_names("Compare OpenAI o1 / o3 on AIME.") == ["OpenAI o1", "OpenAI o3"]
    assert extract_subject_names("How does o3-mini compare to DeepSeek-R1?") == ["DeepSeek R1", "o3-mini"]
    assert extract_subject_names("How many experts does a Switch Transformer layer send each token to?") == [
        "Switch Transformer"
    ]
    assert extract_subject_names("Explain Mamba-2's SSD kernel.") == ["Mamba 2"]
    assert extract_subject_names("How does Mamba use selective state spaces?") == ["Mamba"]
    assert extract_subject_names("What is BERT-Large's masking probability?") == ["BERT-Large"]
    assert extract_subject_names("How does Stable Diffusion 3 work?") == ["Stable Diffusion 3", "Stable Diffusion"]
    assert unverified_subjects(
        "How many experts does a Switch Transformer layer send each token to?", corpus.vectors
    ) == ["Switch Transformer"]


def test_subject_gate_avoids_sentence_prefix_and_non_model_false_refusals() -> None:
    assert extract_subject_names("In Gemma 3, are all layers local sliding-window attention?") == ["Gemma 3", "Gemma"]
    assert extract_subject_names("Does Claude 3.5 Sonnet or Claude 4 Opus use MLA?") == [
        "Claude 3.5",
        "Claude 4",
        "Claude",
    ]
    assert extract_subject_names("Explain Mamba-2 vs FlashAttention-3.") == ["Mamba 2", "FlashAttention 3"]
    assert extract_subject_names("Compare Qwen 2.5 Max vs Llama 3.1 405B FP8 quantization.") == [
        "Qwen 2.5",
        "Llama 3.1",
    ]
    assert extract_subject_names("Compare Flash Attention 3 to Flash Attention 4.") == [
        "FlashAttention 3",
        "FlashAttention 4",
    ]
    assert (
        extract_subject_names("Which papers in Pillars 1, 2, and 3 use FP8, BF16, INT4, or Top-1 routing on GB200/SM90?")
        == []
    )
    assert extract_subject_names("Connect Pillar 3 and Pillar 5 across Table 2, Section 4, and WMT14.") == []


def test_text_exists_respects_decimal_version_boundary() -> None:
    from src.ingestion.chunker import DocumentChunk
    from src.stores.pgvector_store import InMemoryVectorStore

    store = InMemoryVectorStore()
    text = "DeepSeek-V3.2 rivals Claude-4.5-Sonnet and GPT-4."
    store.index_chunks([
        DocumentChunk(
            chunk_id="demo::s00::c00",
            paper_id="demo",
            paper_title="Demo",
            pub_year=2025,
            pillar="attention",
            section_path="Intro",
            section_index=0,
            chunk_index=0,
            raw_text=text,
            context_prefixed_text=text,
            content_hash="h0",
            approx_token_count=12,
        )
    ])
    assert store.text_exists("claude 4") is False
    assert store.text_exists("claude 4.5") is True
    assert store.text_exists("deepseek v3") is False
    assert store.text_exists("deepseek v3.2") is True
    assert store.text_exists("gpt 4") is True


def test_llm_mentioned_models_gate_refuses_unseen_models_without_regex(corpus, tmp_path) -> None:
    q = "How many active experts does Llama 4 Maverick use?"

    class _StubRouter:
        name = "stub-llm-router"

        def classify(self, question: str, resolved_entities=()):
            return RouterLLMOutput(
                query_intent=QueryIntent.SINGLE_FACT_DEFINITION,
                route=R.VECTOR_ONLY,
                confidence=0.92,
                standalone_query=question,
                vector_subquery=question,
                mentioned_models=["Llama 4 Maverick"],
            )

    eng = GraphVectorEngine(
        QueryRouter(corpus.resolver, corpus.graph, corpus.vectors, llm=_StubRouter(), telemetry_path=tmp_path / "t1.jsonl")
    )
    d = eng.router.route(q)
    assert d.route == R.OUT_OF_SCOPE
    assert d.subject_gate_checked is True
    assert d.subject_gate_source == "llm_mentioned_models"
    assert d.unverified_subjects == ["Llama 4 Maverick"]
    assert d.routing_trace["routing"]["refused_at"] == "subject_gate"
    ans = GroundedAnswerSynthesizer(OfflineGroundedGeneratorLLM(), corpus.vectors).synthesize(q, eng.retrieve(q))
    assert ans.refused is True and "Llama 4 Maverick" in ans.answer and not ans.citations


def test_llm_mentioned_models_gate_skips_regex_and_guards_hallucinations(corpus, tmp_path) -> None:
    q = "How does RoPE work in TurboX-99 experiments?"

    class _EmptyModelsRouter:
        name = "stub-llm-router"

        def classify(self, question: str, resolved_entities=()):
            return RouterLLMOutput(
                query_intent=QueryIntent.SINGLE_FACT_DEFINITION,
                route=R.VECTOR_ONLY,
                confidence=0.95,
                standalone_query=question,
                vector_subquery=question,
                mentioned_models=[],
            )

    eng = GraphVectorEngine(
        QueryRouter(
            corpus.resolver, corpus.graph, corpus.vectors, llm=_EmptyModelsRouter(), telemetry_path=tmp_path / "t2.jsonl"
        )
    )
    d = eng.router.route(q)
    assert d.route != R.OUT_OF_SCOPE
    assert d.subject_gate_checked is True
    assert d.subject_gate_source == "llm_mentioned_models"
    ans = GroundedAnswerSynthesizer(OfflineGroundedGeneratorLLM(), corpus.vectors).synthesize(q, eng.retrieve(q))
    assert ans.refused is False

    # Case B: surface-grounding guard + org/generic filter + parameter-size suffix fallback
    assert unverified_mentioned_models("How does DeepSeek-V3 train?", ["GPT-9"], corpus.vectors) == []
    assert (
        unverified_mentioned_models("How did OpenAI build the Transformer?", ["OpenAI", "Transformer"], corpus.vectors)
        == []
    )
    assert unverified_mentioned_models("Why was Llama 3 8B over-trained?", ["Llama 3 8B"], corpus.vectors) == []
    assert (
        unverified_mentioned_models("Compare Phi-4 to DeepSeek-V3.", ["Phi-4", "DeepSeek-V3"], corpus.vectors)
        == ["Phi-4"]
    )


# Live mode -----------------------------------------------------------------


def test_live_mode_reports_every_unmet_dependency(monkeypatch) -> None:
    import psycopg

    from src.api.main import RagService
    from src.config import settings
    from src.stores import neo4j_store

    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(type(settings), "reload", lambda self: self)  # live() re-reads .env; keep the blank key

    def no_neo4j(self):
        raise ConnectionError("refused")

    def no_pg(*a, **k):
        raise psycopg.OperationalError("timeout")

    monkeypatch.setattr(neo4j_store.Neo4jGraphStore, "verify_connectivity", no_neo4j)
    monkeypatch.setattr(psycopg, "connect", no_pg)
    with pytest.raises(RuntimeError) as exc:
        RagService.live()
    msg = str(exc.value)
    assert "GEMINI_API_KEY" in msg and "Neo4j unreachable" in msg and "PostgreSQL unreachable" in msg

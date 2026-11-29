"""Unit tests verifying isolated competitor baselines (Hybrid k=6, HippoRAG 2, ReAct Graph-RAG)."""

from __future__ import annotations

import pytest

from src.evaluation.competitor_baselines import (
    HippoRAG2Baseline,
    LiveHybridVectorBaseline,
    ReActAgenticGraphRAG,
)
from src.generation.synthesizer import OfflineGroundedGeneratorLLM
from src.ingestion.offline_demo import build_offline_corpus


@pytest.fixture(scope="module")
def offline_corpus():
    return build_offline_corpus(seed_only=False)


def test_hybrid_vector_baseline_respects_budget_and_skips_subject_gate(offline_corpus) -> None:
    q = "What is the exact scaled dot-product attention equation?"
    baseline = LiveHybridVectorBaseline(offline_corpus.vectors, OfflineGroundedGeneratorLLM(), top_k=6)
    res, ans = baseline.run(q)

    assert res.decision.subject_gate_checked is True
    assert 1 <= len(res.vector_chunks) <= 6
    assert ans.refused is False and ans.abstained is False
    assert ans.final_validation is not None and ans.final_validation.valid
    assert ans.citations


def test_hipporag2_baseline_builds_dual_node_graph_and_runs_recognition_ppr(offline_corpus) -> None:
    q = "Trace how MHA evolved through GQA to MLA and what W^{DKV} compresses."

    calls = []

    def mock_filter(question: str, triples: list[str]) -> list[int]:
        calls.append((question, list(triples)))
        # Keep top few candidate triples
        return [0, 1, 2, 3]

    hippo = HippoRAG2Baseline(
        offline_corpus.graph,
        offline_corpus.vectors,
        OfflineGroundedGeneratorLLM(),
        top_k=6,
        alpha=0.5,
        passage_node_weight=0.05,
        filter_llm=mock_filter,
    )
    res, ans = hippo.run(q)

    assert len(calls) == 1
    assert hippo._digraph is not None and len(hippo._chunk_nodes) > 0
    assert any(n not in hippo._chunk_nodes for n in hippo._digraph.nodes)
    assert len(res.vector_chunks) == 6
    assert res.vector_chunks[0].mode == "hipporag2_ppr"
    assert res.pipeline_trace["hipporag2"]["dense_fallback_only"] is False
    assert res.decision.subject_gate_checked is True
    assert ans.refused is False and ans.abstained is False
    assert ans.final_validation is not None and ans.final_validation.valid

    # Empty recognition-memory selection falls back cleanly to dense retrieval (e.g., unseen model)
    hippo_empty = HippoRAG2Baseline(
        offline_corpus.graph,
        offline_corpus.vectors,
        OfflineGroundedGeneratorLLM(),
        top_k=6,
        filter_llm=lambda _q, _triples: [],
    )
    res_fb, _ = hippo_empty.run("How many experts does Llama 4 Maverick use?")
    assert res_fb.pipeline_trace["hipporag2"]["dense_fallback_only"] is True
    assert len(res_fb.vector_chunks) <= 6


def test_react_agentic_baseline_executes_tools_caps_steps_and_synthesizes(offline_corpus) -> None:
    script = [
        {"thought": "Inspect neighbors of MLA.", "action": "graph_neighbors", "entity_name": "Multi-head Latent Attention"},
        {"thought": "Find bridge from MHA to MLA.", "action": "graph_bridge_path", "entity_a": "Multi-Head Attention", "entity_b": "Multi-head Latent Attention"},
        {"thought": "Search exact vector details.", "action": "vector_search", "query": "DeepSeek-V2 MLA W^{DKV} KV cache compression"},
        # Repeated call should be deduplicated gracefully
        {"thought": "Repeat search check.", "action": "vector_search", "query": "DeepSeek-V2 MLA W^{DKV} KV cache compression"},
        {"thought": "Done.", "action": "finish"},
    ]

    def mock_step(_q: str, _transcript: str, step_idx: int):
        return script[step_idx - 1]

    react = ReActAgenticGraphRAG(
        offline_corpus.resolver,
        offline_corpus.graph,
        offline_corpus.vectors,
        OfflineGroundedGeneratorLLM(),
        max_steps=5,
        max_passages=6,
        step_llm=mock_step,
    )
    q = "How did MHA evolve into MLA, and what does W^{DKV} compress?"
    res, ans = react.run(q)

    trace = res.pipeline_trace["react"]
    assert trace["steps_taken"] == 5
    actions = [t["action"] for t in trace["tool_trace"]]
    assert actions == ["graph_neighbors", "graph_bridge_path", "vector_search", "vector_search", "finish"]
    assert trace["tool_trace"][3].get("duplicate") is True
    assert 1 <= len(res.vector_chunks) <= 6
    assert res.template_result is not None and res.template_result.paths
    assert ans.refused is False and ans.abstained is False
    assert ans.final_validation is not None and ans.final_validation.valid

    # Aggregate tool path check
    agg_script = [
        {"thought": "Aggregate MITIGATES relations.", "action": "graph_aggregate", "relation_type": "MITIGATES", "min_sources": 2},
        {"thought": "Finish.", "action": "finish"},
    ]
    react_agg = ReActAgenticGraphRAG(
        offline_corpus.resolver,
        offline_corpus.graph,
        offline_corpus.vectors,
        OfflineGroundedGeneratorLLM(),
        max_steps=5,
        step_llm=lambda _q, _tr, idx: agg_script[idx - 1],
    )
    res_agg, ans_agg = react_agg.run("Which bottlenecks are mitigated across multiple papers?")
    assert res_agg.template_result is not None and res_agg.template_result.aggregates
    assert ans_agg.refused is False and ans_agg.final_validation is not None and ans_agg.final_validation.valid

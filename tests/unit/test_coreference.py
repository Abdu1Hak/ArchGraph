"""Tests for guarded conversational follow-up coreference (backend, API, Gemini rewriter, and core.js)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.api.main import RagService, create_app
from src.ingestion.offline_demo import build_offline_corpus
from src.retrieval.coreference import (
    ConversationTurn,
    GeminiCoreferenceRewriter,
    needs_coreference,
    resolve_follow_up,
)

ROOT = Path(__file__).resolve().parents[2]
CORE_JS = ROOT / "src" / "api" / "static" / "core.js"


def _turn(q: str, entities: list[str], ans: str = "Summary answer.", refused: bool = False) -> ConversationTurn:
    return ConversationTurn(question=q, answer_summary=ans, resolved_entities=entities, refused=refused)


def test_coreference_gate_skips_self_contained_expletive_and_empty_history() -> None:
    corpus = build_offline_corpus(seed_only=False)
    hist = [_turn("How does Multi-head Latent Attention compress KV cache?", ["Multi-head Latent Attention"])]

    # Empty history -> never rewrites
    r0 = resolve_follow_up("What is its KV-cache speedup?", [], resolver=corpus.resolver)
    assert not r0.rewritten and r0.resolved_question == "What is its KV-cache speedup?"

    # Self-contained with an internal pronoun after the entity -> never rewrites
    self_q = "What is RMSNorm, and why does it omit mean centering?"
    assert needs_coreference(self_q, hist, resolver=corpus.resolver) == (False, "")
    r1 = resolve_follow_up(self_q, hist, resolver=corpus.resolver)
    assert not r1.rewritten and r1.resolved_question == self_q

    # Dummy expletive 'it' -> never rewrites
    exp_q = "Why is it hard to fold RoPE into MLA?"
    assert needs_coreference(exp_q, hist, resolver=corpus.resolver) == (False, "")

    # Unrelated off-topic question -> never rewrites
    off_q = "Give me a step-by-step recipe for chocolate cake."
    assert needs_coreference(off_q, hist, resolver=corpus.resolver) == (False, "")

    # Self-contained comparison with 2 named entities + pronoun -> never rewrites
    two_q = "How did Pre-LN replace Post-LN, and why did it eliminate warm-up?"
    assert needs_coreference(two_q, hist, resolver=corpus.resolver) == (False, "")


def test_coreference_gate_and_rewrite_on_real_followups() -> None:
    corpus = build_offline_corpus(seed_only=False)
    hist = [
        _turn("How does Grouped-Query Attention reduce KV cache size?", ["Grouped-Query Attention"]),
        _turn("What about GPT-4?", ["GPT-4"], refused=True),  # refused turn must be ignored!
    ]

    cases = [
        ("What is its KV-cache trade-off?", "Grouped-Query Attention's"),
        ("How does MLA improve on it?", "improve on Grouped-Query Attention"),
        ("How does FlashAttention-4 improve on it?", "improve on Grouped-Query Attention"),
        ("Compare it to Multi-head Latent Attention.", "Compare Grouped-Query Attention to Multi-head Latent Attention"),
        ("What about Multi-head Latent Attention?", "compare to Grouped-Query Attention"),
        ("Why does that method outperform MQA?", "Grouped-Query Attention"),
    ]
    for q, expected_sub in cases:
        needed, _ = needs_coreference(q, hist, resolver=corpus.resolver)
        assert needed, f"Expected coreference trigger for {q!r}"
        res = resolve_follow_up(q, hist, resolver=corpus.resolver)
        assert res.rewritten
        assert expected_sub.lower() in res.resolved_question.lower(), (
            f"Expected {expected_sub!r} in {res.resolved_question!r}"
        )


def test_api_followup_e2e_preserves_canonical_flow_and_refusals() -> None:
    corpus = build_offline_corpus(seed_only=False)
    svc = RagService.offline(corpus=corpus)
    client = TestClient(create_app(svc))

    # Turn 1 (canonical standalone, no history)
    r1 = client.post("/query", json={"question": "How does Grouped-Query Attention reduce KV cache memory?"})
    assert r1.status_code == 200
    j1 = r1.json()
    assert j1["resolved_question"] is None
    assert "coreference" not in j1["pipeline_trace"]
    turn1 = {
        "question": "How does Grouped-Query Attention reduce KV cache memory?",
        "answer_summary": j1["answer"][:250],
        "resolved_entities": [e["canonical_name"] for e in j1["resolved_entities"] if e["entity_type"] != "Paper"],
        "refused": j1["refused"],
    }

    # Turn 2a (follow-up pronoun -> rewrites & resolves GQA + MLA, passes citation gate)
    r2 = client.post(
        "/query",
        json={"question": "Compare it to Multi-head Latent Attention.", "history": [turn1]},
    )
    assert r2.status_code == 200
    j2 = r2.json()
    assert j2["refused"] is False
    assert j2["resolved_question"] and "Grouped-Query Attention" in j2["resolved_question"]
    assert j2["pipeline_trace"]["coreference"]["rewritten"] is True
    assert j2["citation_gate"]["status"] in {"PASS", "REPAIRED_PASS"}
    assert "arch_component::grouped_query_attention" in j2["resolved_entity_ids"]
    assert "arch_component::multi_head_latent_attention" in j2["resolved_entity_ids"]

    # Turn 2b (unindexed model inside follow-up -> rewrites 'it' AND still refuses Llama 5 via Pattern 6/6)
    r_oob = client.post("/query", json={"question": "Compare it to Llama 5.", "history": [turn1]})
    assert r_oob.status_code == 200
    j_oob = r_oob.json()
    assert j_oob["refused"] is True
    assert "Llama 5" in j_oob["unverified_subjects"]
    assert j_oob["pipeline_trace"]["flow_pattern"]["id"] == 6

    # Turn 2c (unrelated off-topic query even with history -> NOT rewritten & refuses via Pattern 6/6)
    r_off = client.post(
        "/query",
        json={"question": "Give me a step-by-step recipe for chocolate cake.", "history": [turn1]},
    )
    assert r_off.status_code == 200
    j_off = r_off.json()
    assert j_off["refused"] is True and j_off["resolved_question"] is None
    assert "coreference" not in j_off["pipeline_trace"]


def test_gemini_coreference_rewriter_uses_interactions_and_preserves_subjects() -> None:
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(
            output_text="How does Llama 5 compare to Grouped-Query Attention?",
            usage=SimpleNamespace(total_input_tokens=80, total_output_tokens=12, total_tokens=92),
        )

    client = SimpleNamespace(interactions=SimpleNamespace(create=create))
    rewriter = GeminiCoreferenceRewriter(client=client, model="gemini-3.5-flash-lite")
    hist = [_turn("What is Grouped-Query Attention?", ["Grouped-Query Attention"])]

    res = resolve_follow_up("Compare it to Llama 5.", hist, rewriter=rewriter)
    assert len(calls) == 1 and calls[0]["store"] is False
    assert res.rewritten and "Grouped-Query Attention" in res.resolved_question and "Llama 5" in res.resolved_question

    # Guard against LLM dropping an unindexed model name -> falls back to deterministic rewrite preserving GPT-4
    def drop_client_create(**kw):
        return SimpleNamespace(output_text="Compare Grouped-Query Attention.")

    rewriter_bad = GeminiCoreferenceRewriter(
        client=SimpleNamespace(interactions=SimpleNamespace(create=drop_client_create)),
        model="gemini-3.5-flash-lite",
    )
    res_safe = resolve_follow_up("Compare it to GPT-4.", hist, rewriter=rewriter_bad)
    assert res_safe.rewritten and "GPT-4" in res_safe.resolved_question and "Grouped-Query Attention" in res_safe.resolved_question


def test_frontend_core_js_sends_history_only_on_unresolved_followup() -> None:
    assert shutil.which("node"), "Node.js is required to test core.js"
    js = r"""
const fs = require("fs");
const vm = require("vm");
const noopEl = () => ({ value: "", style: {}, classList: { add(){}, remove(){}, toggle(){} }, append(){}, addEventListener(){}, scrollIntoView(){} });
const sandbox = {
  window: {}, document: { getElementById: () => noopEl(), createElement: () => noopEl(), body: { classList: { add(){}, remove(){} } } },
  fetch: async () => ({ ok: true, json: async () => ({}) }),
  performance: { now: () => 0 }, requestAnimationFrame: (fn) => {},
  RegExp, Set, Map, Object, Array, String, Number, Math, Boolean, JSON,
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const cases = JSON.parse(process.argv[2]);
process.stdout.write(JSON.stringify(cases.map((q) => sandbox.looksLikeFollowUp(q))));
"""
    questions = [
        # Standalone / default -> MUST be false (never sends history)
        "What is the exact scaled dot-product attention equation?",
        "What is RMSNorm, and why does it omit mean centering?",
        "What attention variant does Llama 5 use, and what context length does it support?",
        "Why is it hard to fold RoPE into MLA?",
        "Trace the attention head progression from MHA to MQA and GQA.",
        "Give me a step-by-step recipe for chocolate cake.",
        # Unresolved follow-up references -> MUST be true
        "How does FlashAttention-4 improve on it?",
        "What is its FP8 speedup?",
        "What about Multi-head Latent Attention?",
        "Compare it to DeepSeek-V2.",
        "How does that method avoid memory fragmentation?",
    ]
    proc = subprocess.run(
        ["node", "-e", js, str(CORE_JS), json.dumps(questions)],
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    results = json.loads(proc.stdout)
    assert results[:6] == [False] * 6, f"False positive follow-up detection: {list(zip(questions[:6], results[:6]))}"
    assert results[6:] == [True] * 5, f"Missed follow-up detection: {list(zip(questions[6:], results[6:]))}"

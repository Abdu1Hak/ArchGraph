"""Mention-link expansion, pool rerank, bridge rerank, Hybrid second pass and reranker prompt v2 (no network)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.evaluation.competitor_baselines import LiveHybridVectorBaseline
from src.generation.synthesizer import OfflineGroundedGeneratorLLM
from src.ingestion.offline_demo import build_offline_corpus
from src.retrieval.engine import GraphVectorEngine
from src.retrieval.mention_expansion import ExpansionCandidate, MentionExpander
from src.retrieval.router import QueryRouter
from src.stores.reranker import GeminiApiReranker, RERANK_PROMPTS


# ---------------------------------------------------------------- MentionExpander

class _Graph:
    """export_graph(include_chunks=True) shape: entity nodes + MENTIONED_IN edges entity -> chunk."""

    def __init__(self, mentions, names):
        self.mentions, self.names = mentions, names

    def export_graph(self, include_chunks=False):
        nodes = [{"entity_id": e, "canonical_name": n, "aliases": [], "entity_type": "ModelFamily"} for e, n in self.names.items()]
        chunks = sorted({c for cs in self.mentions.values() for c in cs})
        nodes += [{"entity_id": c, "entity_type": "Chunk"} for c in chunks]
        edges = [{"source": e, "relation_type": "MENTIONED_IN", "target": c} for e, cs in self.mentions.items() for c in cs]
        return {"nodes": nodes, "edges": edges}


def _expander(**kw):
    filler = {f"z::s{i:02d}::c00" for i in range(40)}
    mentions = {
        "model::bridge": {"a::s01::c00", "b::s02::c00"},               # rare: P1 (paper a) -> P2 (paper b)
        "model::common": {"a::s01::c00", "c::s03::c00"} | filler,      # in 42 chunks: above the fan-out cap
        "model::named": {"a::s01::c00", "d::s04::c00"},                # named in the question
        "model::same_paper": {"a::s01::c00", "a::s05::c00"},
    }
    names = {"model::bridge": "DeepSeek-V3.2", "model::common": "Transformer", "model::named": "Gemma 3",
             "model::same_paper": "Other Thing"}
    return MentionExpander(_Graph(mentions, names), **kw)


def test_expansion_follows_rare_entities_across_papers_and_names_the_link():
    out = _expander().expand(["a::s01::c00"], question="Which leaderboard ranks Gemma 3?")
    ids = [c.chunk_id for c in out]
    assert ids[0] == "b::s02::c00"                       # cross-paper link through the rare bridge ranks first
    assert out[0].via == ["DeepSeek-V3.2"] and out[0].seed == "a::s01::c00"
    assert "c::s03::c00" not in ids                       # only linked via a common entity (fan-out > cap)
    assert "d::s04::c00" not in ids                       # only linked via an entity the question names
    assert "a::s05::c00" in ids                           # same-paper links still count, with less weight
    assert out[ids.index("a::s05::c00")].score < out[0].score


def test_expansion_respects_exclude_limit_and_question_entity_switch():
    e = _expander(skip_question_entities=False)
    out = e.expand(["a::s01::c00"], question="Gemma 3", exclude={"b::s02::c00"}, limit=1)
    assert len(out) == 1 and out[0].chunk_id != "b::s02::c00"
    assert "d::s04::c00" in [c.chunk_id for c in e.expand(["a::s01::c00"], question="Gemma 3")]


# ---------------------------------------------------------------- engine pool rerank / bridge rerank

class _RecordingReranker:
    name = "fake"
    max_candidates = 60

    def __init__(self, prefer=None):
        self.calls, self.prefer = [], prefer

    def score(self, query, passages):
        self.calls.append((query, list(passages)))
        return [1.0 if (self.prefer and self.prefer in p) else 0.1 + 0.001 * (len(passages) - i) for i, p in enumerate(passages)]


class _FixedExpander:
    def __init__(self, chunk_id):
        self.chunk_id, self.seen = chunk_id, None

    def expand(self, seeds, question="", exclude=(), limit=10):
        self.seen = (list(seeds), set(exclude))
        return [ExpansionCandidate(self.chunk_id, 1.0, ["Bridge Entity"], seeds[0])]


@pytest.fixture(scope="module")
def corpus():
    return build_offline_corpus(seed_only=False)


def _engine(corpus, **kw):
    return GraphVectorEngine(QueryRouter(corpus.resolver, corpus.graph, corpus.vectors), **kw)


Q = "Trace how MHA evolved through GQA to MLA and what W^{DKV} compresses."


def test_pool_rerank_scores_full_vector_pool_plus_tagged_expansion_and_keeps_final_k(corpus, monkeypatch):
    all_ids = [c.chunk_id for c in corpus.vectors.search_hybrid_rrf("unrelated zzz", top_k=400)]
    target = all_ids[-1]
    rr = _RecordingReranker(prefer="[Graph link: mentions Bridge Entity")
    monkeypatch.setattr(corpus.vectors, "default_reranker", rr, raising=False)
    exp = _FixedExpander(target)
    eng = _engine(corpus, pool_rerank=True, pool_vector_k=20, mention_expander=exp, final_k=6)
    res = eng.retrieve(Q, graph_top_k=8, vector_top_k=6)
    final_query, passages = rr.calls[-1]
    rrf20 = {c.chunk_id for c in corpus.vectors.search_hybrid_rrf(Q, top_k=20)}
    trace = res.pipeline_trace["unified_rerank"]
    assert trace["mode"] == "pool_rerank" and final_query == Q
    assert trace["pool"] >= len(rrf20) and target in trace["expansion_candidates"]
    assert sum(p.startswith("[Graph link:") for p in passages) == 1
    kept = {c.chunk_id for c in res.vector_chunks} | {c.chunk_id for c in res.supporting_chunks}
    assert len(kept) <= 6 and target in kept and target in trace["expansion_kept"]
    assert rrf20 <= exp.seen[1]                                    # expansion never re-adds pool chunks


def test_bridge_rerank_has_no_reserved_slots_and_queries_the_missing_fact(corpus, monkeypatch):
    rr = _RecordingReranker()
    monkeypatch.setattr(corpus.vectors, "default_reranker", rr, raising=False)

    class _BR:
        def resolve(self, question, passages, hints):
            return ["grouped query attention heads"], {"complete": False, "missing": "the GQA head count", "fallback": False}

    eng = _engine(corpus, bridge_resolver=_BR(), bridge_rerank=True, final_k=6)
    res = eng.retrieve(Q, graph_top_k=3, vector_top_k=6)
    q, _ = rr.calls[-1]
    assert "Still needed: the GQA head count" in q
    assert res.pipeline_trace["bridge_resolver"]["mode"] == "rerank"
    assert len({c.chunk_id for c in res.vector_chunks} | {c.chunk_id for c in res.supporting_chunks}) <= 6


# ---------------------------------------------------------------- Hybrid second pass (equal-budget control)

def test_hybrid_second_pass_reranks_twice_over_a_larger_pool(corpus):
    rr = _RecordingReranker()
    hyb = LiveHybridVectorBaseline(corpus.vectors, OfflineGroundedGeneratorLLM(), reranker=rr, top_k=6,
                                   candidate_k=20, second_pass=True, second_pass_k=10)
    hits = hyb.retrieve_hits(Q)
    assert len(rr.calls) == 2 and len(rr.calls[1][1]) > 20 and all(q == Q for q, _ in rr.calls)
    assert len(hits) == 6 and all(h.mode == "hybrid_2pass" for h in hits)
    one = LiveHybridVectorBaseline(corpus.vectors, OfflineGroundedGeneratorLLM(), reranker=_RecordingReranker(), top_k=6)
    assert len(one.retrieve_hits(Q)) == 6


# ---------------------------------------------------------------- reranker prompt version

class _Client:
    def __init__(self):
        self.system = None
        self.interactions = SimpleNamespace(create=self.create)

    def create(self, model, system_instruction, input, response_format, store):
        self.system = system_instruction
        return SimpleNamespace(output_text=json.dumps({"scores": [{"index": 0, "score": 0.7}]}), usage=None)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_reranker_uses_the_selected_prompt_and_rejects_unknown(version):
    c = _Client()
    rr = GeminiApiReranker(client=c, model="m", prompt_version=version)
    assert rr.score("q", ["p"]) == [0.7]
    assert c.system == RERANK_PROMPTS[version]
    with pytest.raises(ValueError):
        GeminiApiReranker(client=c, prompt_version="v9")

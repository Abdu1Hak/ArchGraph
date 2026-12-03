"""Isolated competitor baselines for apples-to-apples live 35-paper benchmarking.

Implements faithful, standalone baseline retrieval adapters over the shared Neo4j
graph store, PostgreSQL + pgvector store, embedder, reranker, generator, and
4-rung Citation Gate without altering ArchGraph-RAG's production pipeline:

1. `LiveHybridVectorBaseline`: Dense HNSW + PostgreSQL BM25 RRF + GeminiApiReranker (`top_k=6`).
2. `HippoRAG2Baseline`: ICML 2025 Dual-Node Graph (Phrase Entities + Chunk Passage nodes),
   dense query-to-triple + query-to-passage scoring, online LLM Recognition Memory triple
   filtering, and balanced Dual-Node Personalized PageRank (`alpha=0.5`, inverse-frequency
   phrase weights + `passage_node_weight=0.05`).
3. `ReActAgenticGraphRAG`: Iterative `Thought -> Tool Call -> Observation` loop (`max_steps=5`,
   `temperature=0.0`) with `vector_search`, `graph_neighbors`, `graph_bridge_path`,
   `graph_aggregate`, and `finish` over the exact same stores.
4. `ArchGraphLiveAdapter`: Thin wrapper around `RagService.live()` for uniform harness timing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import re
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field

from src.config import settings
from src.generation.synthesizer import GroundedAnswer, GroundedAnswerSynthesizer
from src.ingestion.rate_limiter import AllModelsExhaustedError
from src.retrieval.cypher_templates import CypherTemplateCatalog, CypherTemplateId, TemplateResult, validate_params
from src.retrieval.ppr import PLUMBING_RELATIONS, _run_pagerank
from src.retrieval.routing_models import QueryIntent, RouteType, RoutingDecision
from src.retrieval.engine import RetrievalResult
from src.retrieval.verbalizer import REL_PHRASES, verbalize_hop
from src.stores.pgvector_store import CrossEncoderReranker, RetrievedChunk, TokenInteractionReranker


def _static_decision(question: str, route: RouteType, router_model: str, template_id: Optional[CypherTemplateId] = None) -> RoutingDecision:
    return RoutingDecision(
        question=question,
        standalone_query=question,
        vector_subquery=question,
        route=route,
        original_route=route,
        query_intent=QueryIntent.SINGLE_FACT_DEFINITION if route == RouteType.VECTOR_ONLY else QueryIntent.UNSTRUCTURED_GRAPH_EXPLORATION,
        confidence=1.0,
        cypher_template_id=template_id,
        router_model=router_model,
        subject_gate_checked=True,  # Competitors rely on their own retrieval + grounded abstention
        subject_gate_source="none",
    )


def _governed_json_interaction(
    *,
    system_instruction: str,
    user_input: str,
    schema: Dict[str, Any],
    model: str,
    component: str = "router",
    client: Any = None,
    max_tokens_est: int = 220,
) -> Tuple[str, str]:
    """Run one `temperature=0.0` Interactions JSON-schema call via the shared RateLimitGovernor."""
    from src.ingestion.chunker import estimate_tokens
    from src.ingestion.rate_limiter import get_governor
    from src.usage import interaction_usage, record_usage

    if client is None:
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set for competitor baseline LLM call.")
        from google import genai

        client = genai.Client(api_key=settings.gemini_api_key)

    governor = get_governor()
    est = estimate_tokens(system_instruction) + estimate_tokens(user_input) + max_tokens_est
    waited = governor.wait_needed(model, est)
    interaction, used_model = governor.call_with_fallback(
        settings.text_model_chain(model),
        lambda m: client.interactions.create(
            model=m,
            system_instruction=system_instruction,
            input=user_input,
            generation_config={"temperature": 0.0},
            response_format={"type": "text", "mime_type": "application/json", "schema": schema},
            store=False,
        ),
        est,
        actual_tokens=lambda i: interaction_usage(i)[2],
    )
    inp, out, _ = interaction_usage(interaction)
    record_usage(component, used_model, inp, out, requests=1, waited_s=waited)
    raw = getattr(interaction, "output_text", None) or ""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw.strip())
    return cleaned, used_model


# ---------------------------------------------------------------------------
# S1: Modern Hybrid Vector RAG (RRF + Rerank, top_k=6)
# ---------------------------------------------------------------------------


class LiveHybridVectorBaseline:
    key = "S1_HYBRID"
    label = "Hybrid Vector RAG (RRF + Rerank, k=6)"

    def __init__(
        self,
        vectors: Any,
        generator: Any,
        reranker: Optional[CrossEncoderReranker] = None,
        top_k: int = 6,
        candidate_k: int = 15,
        second_pass: bool = False,
        second_pass_k: int = 10,
    ) -> None:
        self.vectors = vectors
        self.reranker = reranker or getattr(vectors, "default_reranker", None) or TokenInteractionReranker()
        self.top_k = top_k
        self.candidate_k = max(candidate_k, top_k)
        # second_pass: equal-budget control for ArchGraph-RAG's pool rerank + mention expansion. After the first
        # rerank, a pseudo-relevance search (question + text of the top 2 passages) adds `second_pass_k` new chunks,
        # and one more rerank over all candidates picks the final `top_k`. Same reranker calls, no graph.
        self.second_pass = second_pass
        self.second_pass_k = second_pass_k
        self.synthesizer = GroundedAnswerSynthesizer(generator, vectors, max_passages=top_k)

    def retrieve_hits(self, question: str) -> List[RetrievedChunk]:
        if not self.second_pass:
            return self.vectors.search_hybrid_reranked(
                question, top_k=self.top_k, candidate_k=self.candidate_k, reranker=self.reranker)
        first = self.vectors.search_hybrid_reranked(
            question, top_k=self.candidate_k, candidate_k=self.candidate_k, reranker=self.reranker)
        prf = question + "\n" + "\n".join(c.raw_text[:600] for c in first[:2])
        seen = {c.chunk_id for c in first}
        extra = [c for c in self.vectors.search_hybrid_rrf(prf, top_k=self.candidate_k) if c.chunk_id not in seen]
        pool = list(first) + extra[: self.second_pass_k]
        scores = self.reranker.score(question, [c.context_prefixed_text for c in pool])
        order = sorted(range(len(pool)), key=lambda i: -scores[i])[: self.top_k]
        return [replace(pool[i], score=float(scores[i]), rank=r, mode="hybrid_2pass") for r, i in enumerate(order, 1)]

    def run(self, question: str) -> Tuple[RetrievalResult, GroundedAnswer]:
        hits = self.retrieve_hits(question)
        res = RetrievalResult(
            decision=_static_decision(question, RouteType.VECTOR_ONLY, "none"),
            vector_chunks=hits,
        )
        return res, self.synthesizer.synthesize(question, res)


# ---------------------------------------------------------------------------
# S2: HippoRAG 2 (Dual-Node Entity+Passage PPR + Online LLM Recognition Memory)
# ---------------------------------------------------------------------------


class _TripleSelection(BaseModel):
    selected_indices: List[int] = Field(default_factory=list)


_HIPPO2_FILTER_SYSTEM = (
    "You act as the HippoRAG 2 recognition memory filter.\n"
    "Given a research question and numbered candidate knowledge-graph triples, select ONLY the triple "
    "indices genuinely relevant to answering the question (even indirectly across multi-hop bridges).\n"
    "Return JSON matching the schema with `selected_indices` sorted by usefulness (up to 10 indices; return [] "
    "if none are relevant, such as for unindexed external models or unrelated domains)."
)


@dataclass(frozen=True)
class _HippoTriple:
    source: str
    relation_type: str
    target: str
    source_name: str
    target_name: str
    text: str


class HippoRAG2Baseline:
    """Faithful ICML 2025 HippoRAG 2 over the shared Neo4j graph and pgvector chunks."""

    key = "S2_HIPPORAG2"
    label = "HippoRAG 2 (Dual-Node PPR + Recognition Memory)"

    def __init__(
        self,
        graph: Any,
        vectors: Any,
        generator: Any,
        *,
        top_k: int = 6,
        triple_top_k: int = 15,
        dense_top_k: int = 20,
        alpha: float = 0.5,
        passage_node_weight: float = 0.05,
        filter_model: Optional[str] = None,
        filter_llm: Optional[Callable[[str, List[str]], List[int]]] = None,
        client: Any = None,
    ) -> None:
        self.graph = graph
        self.vectors = vectors
        self.top_k = top_k
        self.triple_top_k = triple_top_k
        self.dense_top_k = dense_top_k
        self.alpha = float(alpha)
        self.passage_node_weight = float(passage_node_weight)
        self.filter_model = filter_model or settings.router_model
        self.filter_llm = filter_llm
        self._client = client
        self.synthesizer = GroundedAnswerSynthesizer(generator, vectors, max_passages=top_k)

        self._digraph: Optional[nx.DiGraph] = None
        self._chunk_nodes: Set[str] = set()
        self._node_specificity: Dict[str, float] = {}
        self._triples: List[_HippoTriple] = []
        self._triple_matrix: Optional[np.ndarray] = None

    @staticmethod
    def _norm_vec(v: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float32)
        n = float(np.linalg.norm(arr))
        return (arr / n).astype(np.float32) if n > 0 else arr

    def _ensure_index(self) -> None:
        if self._digraph is not None:
            return
        exported = self.graph.export_graph(include_chunks=True)
        nodes = exported.get("nodes", [])
        edges = exported.get("edges", [])

        digraph = nx.DiGraph()
        names: Dict[str, str] = {}
        chunk_nodes: Set[str] = set()
        raw_chunk_counts: Dict[str, int] = {}
        entity_chunks: Dict[str, Set[str]] = {}

        for n in nodes:
            nid = n["entity_id"]
            digraph.add_node(nid)
            names[nid] = n.get("canonical_name") or nid
            if n.get("entity_type") == "Chunk":
                chunk_nodes.add(nid)
            else:
                raw_chunk_counts[nid] = int(n.get("chunk_count") or 0)
                for cid in n.get("source_chunk_ids") or ():
                    entity_chunks.setdefault(nid, set()).add(cid)

        def add_bi(u: str, v: str, fwd_w: float, rev_w: float) -> None:
            if u == v:
                return
            for a, b, w in ((u, v, fwd_w), (v, u, rev_w)):
                prev = digraph[a][b]["weight"] if digraph.has_edge(a, b) else 0.0
                if w > prev:
                    digraph.add_edge(a, b, weight=w)

        seen_triples: Set[Tuple[str, str, str]] = set()
        triples: List[_HippoTriple] = []

        for e in edges:
            src, rel, tgt = e["source"], e["relation_type"], e["target"]
            if src == tgt:
                continue
            if rel in PLUMBING_RELATIONS:
                # Connect entity/paper node <-> chunk passage node directly (dual-node graph)
                if src in chunk_nodes and tgt not in chunk_nodes:
                    entity_chunks.setdefault(tgt, set()).add(src)
                elif tgt in chunk_nodes and src not in chunk_nodes:
                    entity_chunks.setdefault(src, set()).add(tgt)
                add_bi(src, tgt, 1.0, 1.0)
                continue

            w = 0.5 if rel == "INTRODUCES" else 1.0
            add_bi(src, tgt, w, w * 0.75)
            for cid in e.get("source_chunk_ids") or ():
                if cid in chunk_nodes:
                    entity_chunks.setdefault(src, set()).add(cid)
                    entity_chunks.setdefault(tgt, set()).add(cid)
                    add_bi(src, cid, 1.0, 1.0)
                    add_bi(tgt, cid, 1.0, 1.0)

            key = (src, rel, tgt)
            if key not in seen_triples and src not in chunk_nodes and tgt not in chunk_nodes:
                seen_triples.add(key)
                sname, tname = names.get(src, src), names.get(tgt, tgt)
                rel_phrase = REL_PHRASES.get(rel, rel.replace("_", " ").lower())
                triples.append(_HippoTriple(src, rel, tgt, sname, tname, f"{sname} {rel_phrase} {tname}"))

        for eid in digraph.nodes:
            if eid not in chunk_nodes:
                cnt = max(raw_chunk_counts.get(eid, 0), len(entity_chunks.get(eid, ())), 1)
                self._node_specificity[eid] = 1.0 / float(cnt)

        if triples:
            texts = [t.text for t in triples]
            hashes = ["hippo2_triple::" + hashlib.sha256(txt.encode("utf-8")).hexdigest()[:24] for txt in texts]
            vecs = self.vectors.embedder.embed_documents(texts, hashes)
            mat = np.vstack([self._norm_vec(v) for v in vecs]).astype(np.float32)
        else:
            mat = np.zeros((0, int(getattr(self.vectors.embedder, "dim", 768))), dtype=np.float32)

        self._digraph = digraph
        self._chunk_nodes = chunk_nodes
        self._triples = triples
        self._triple_matrix = mat

    def _filter_triples(self, question: str, candidates: Sequence[Tuple[int, _HippoTriple, float]]) -> List[Tuple[_HippoTriple, float]]:
        if not candidates:
            return []
        formatted = [f"[{i}] {t.text}" for i, (_, t, _) in enumerate(candidates)]
        if self.filter_llm is not None:
            picked = list(self.filter_llm(question, formatted))
        else:
            user_input = f"QUESTION: {question}\n\nCANDIDATE TRIPLES:\n" + "\n".join(formatted)
            cleaned, _ = _governed_json_interaction(
                system_instruction=_HIPPO2_FILTER_SYSTEM,
                user_input=user_input,
                schema=_TripleSelection.model_json_schema(),
                model=self.filter_model,
                component="router",
                client=self._client,
                max_tokens_est=120,
            )
            picked = _TripleSelection.model_validate_json(cleaned).selected_indices
        out: List[Tuple[_HippoTriple, float]] = []
        seen: Set[int] = set()
        for idx in picked:
            if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
                seen.add(idx)
                _, tr, sim = candidates[idx]
                out.append((tr, sim))
                if len(out) >= 10:
                    break
        return out

    def retrieve(self, question: str) -> RetrievalResult:
        self._ensure_index()
        assert self._digraph is not None and self._triple_matrix is not None

        qvec = self._norm_vec(self.vectors.embedder.embed_query(question))
        candidates: List[Tuple[int, _HippoTriple, float]] = []
        if len(self._triples):
            sims = self._triple_matrix @ qvec
            order = np.argsort(-sims)[: self.triple_top_k]
            candidates = [(int(i), self._triples[int(i)], float(sims[int(i)])) for i in order]

        kept_triples = self._filter_triples(question, candidates)
        dense_hits = self.vectors.search_dense(question, top_k=self.dense_top_k)

        if not kept_triples:
            top_passages = dense_hits[: self.top_k]
        else:
            reset: Dict[str, float] = {}
            for tr, sim in kept_triples:
                w = max(sim, 0.05)
                reset[tr.source] = reset.get(tr.source, 0.0) + w * self._node_specificity.get(tr.source, 1.0)
                reset[tr.target] = reset.get(tr.target, 0.0) + w * self._node_specificity.get(tr.target, 1.0)

            if dense_hits:
                d_scores = [max(0.0, float(h.score)) for h in dense_hits]
                d_min, d_max = min(d_scores), max(d_scores)
                span = (d_max - d_min) if d_max > d_min else 1.0
                for h, sc in zip(dense_hits, d_scores):
                    if h.chunk_id in self._chunk_nodes:
                        norm_sc = (sc - d_min) / span if d_max > d_min else 1.0
                        reset[h.chunk_id] = reset.get(h.chunk_id, 0.0) + self.passage_node_weight * norm_sc

            total_w = sum(reset.values())
            if total_w <= 0:
                top_passages = dense_hits[: self.top_k]
            else:
                pers = {nid: val / total_w for nid, val in reset.items()}
                ppr_scores = _run_pagerank(self._digraph, self.alpha, pers)
                ranked_cids = sorted(
                    (cid for cid in self._chunk_nodes if ppr_scores.get(cid, 0.0) > 0.0),
                    key=lambda cid: (-ppr_scores[cid], cid),
                )[: self.top_k]
                fetched = self.vectors.fetch_chunks_by_ids(ranked_cids)
                from dataclasses import replace

                top_passages = [
                    replace(ch, score=float(ppr_scores.get(ch.chunk_id, 0.0)), rank=i, mode="hipporag2_ppr")
                    for i, ch in enumerate(fetched, start=1)
                ]
                if len(top_passages) < self.top_k:
                    seen_cids = {c.chunk_id for c in top_passages}
                    for dh in dense_hits:
                        if dh.chunk_id not in seen_cids:
                            seen_cids.add(dh.chunk_id)
                            top_passages.append(dh)
                            if len(top_passages) >= self.top_k:
                                break

        res = RetrievalResult(
            decision=_static_decision(question, RouteType.HYBRID_PARALLEL, self.filter_model),
            vector_chunks=top_passages[: self.top_k],
            pipeline_trace={
                "hipporag2": {
                    "candidate_triples": len(candidates),
                    "kept_triples": [t.text for t, _ in kept_triples],
                    "dense_fallback_only": not bool(kept_triples),
                }
            },
        )
        return res

    def run(self, question: str) -> Tuple[RetrievalResult, GroundedAnswer]:
        res = self.retrieve(question)
        return res, self.synthesizer.synthesize(question, res)


# ---------------------------------------------------------------------------
# S3: ReAct Agentic Graph-RAG (Iterative Tool-Calling Loop, max_steps=5)
# ---------------------------------------------------------------------------


_ALLOWED_AGG_RELS = (
    "EXTENDS", "REPLACES_IN", "REQUIRES", "ADOPTS_COMPONENT",
    "CAUSES_BOTTLENECK", "MITIGATES", "MODIFIES_HYPERPARAMETER",
    "OUTPERFORMS_ON", "EVALUATED_ON", "INTRODUCES",
)


class _ReActStep(BaseModel):
    thought: str
    action: Literal["vector_search", "graph_neighbors", "graph_bridge_path", "graph_aggregate", "finish"]
    query: Optional[str] = None
    entity_name: Optional[str] = None
    entity_a: Optional[str] = None
    entity_b: Optional[str] = None
    relation_type: Optional[str] = None
    min_sources: int = 1


_REACT_SYSTEM = (
    "You are an iterative ReAct Graph-RAG agent answering questions over a 35-paper LLM architecture corpus "
    "(2017-2026) backed by pgvector chunks and a Neo4j knowledge graph.\n"
    "At each step, inspect your prior observations and choose ONE action:\n"
    "- vector_search(query): hybrid dense+BM25+rerank search over paper chunks.\n"
    "- graph_neighbors(entity_name): 1-hop typed relations & evidence around a named entity.\n"
    "- graph_bridge_path(entity_a, entity_b): shortest 1..3-hop paths connecting two entities.\n"
    "- graph_aggregate(relation_type, min_sources, entity_name): aggregate corpus-wide targets for one of "
    + ", ".join(_ALLOWED_AGG_RELS)
    + ".\n"
    "- finish(): stop calling tools once you have gathered enough cited evidence OR confirmed the topic is absent.\n"
    "Gather targeted evidence concisely without repeating identical tool calls."
)


class ReActAgenticGraphRAG:
    """Iterative ReAct tool-calling Graph-RAG baseline (`max_steps=5`, `temperature=0.0`)."""

    key = "S3_REACT"
    label = "ReAct Agentic Graph-RAG (max_steps=5)"

    def __init__(
        self,
        resolver: Any,
        graph: Any,
        vectors: Any,
        generator: Any,
        *,
        reranker: Optional[CrossEncoderReranker] = None,
        max_steps: int = 5,
        max_passages: int = 6,
        step_model: Optional[str] = None,
        step_llm: Optional[Callable[[str, str, int], _ReActStep | Dict[str, Any]]] = None,
        client: Any = None,
    ) -> None:
        self.resolver = resolver
        self.graph = graph
        self.vectors = vectors
        self.reranker = reranker or getattr(vectors, "default_reranker", None) or TokenInteractionReranker()
        self.catalog = CypherTemplateCatalog(reranker=self.reranker)
        self.max_steps = max(1, int(max_steps))
        self.max_passages = max_passages
        self.step_model = step_model or settings.router_model
        self.step_llm = step_llm
        self._client = client
        self.synthesizer = GroundedAnswerSynthesizer(generator, vectors, max_passages=max_passages)

    def _resolve_one_entity(self, raw_name: Optional[str]) -> Optional[str]:
        name = (raw_name or "").strip()
        if not name:
            return None
        hits = [eid for eid in self.resolver.resolve_text_mentions_in_chunk(name) if self.graph.has_entity(eid)]
        if hits:
            non_paper = [e for e in hits if not e.startswith("paper::")]
            return non_paper[0] if non_paper else hits[0]
        if hasattr(self.resolver, "link_query_entity_detailed"):
            links = self.resolver.link_query_entity_detailed(
                name,
                embed_fn=None,
                candidate_filter=self.graph.has_entity,
            )
            if links:
                return links[0].entity_id
        low = name.lower()
        for eid, node in getattr(self.resolver, "nodes", {}).items():
            if not self.graph.has_entity(eid):
                continue
            cname = (node.canonical_name or "").lower()
            if low == cname or (len(low) >= 4 and low in cname):
                return eid
        return None

    def _next_step(self, question: str, transcript: str, step_idx: int) -> _ReActStep:
        if self.step_llm is not None:
            raw = self.step_llm(question, transcript, step_idx)
            return raw if isinstance(raw, _ReActStep) else _ReActStep.model_validate(raw)
        user_input = (
            f"QUESTION: {question}\n"
            f"STEP: {step_idx} of {self.max_steps}\n\n"
            f"PRIOR OBSERVATIONS:\n{transcript or '(none yet)'}"
        )
        cleaned, _ = _governed_json_interaction(
            system_instruction=_REACT_SYSTEM,
            user_input=user_input,
            schema=_ReActStep.model_json_schema(),
            model=self.step_model,
            component="router",
            client=self._client,
            max_tokens_est=220,
        )
        return _ReActStep.model_validate_json(cleaned)

    def retrieve(self, question: str) -> RetrievalResult:
        chunk_buf: Dict[str, RetrievedChunk] = {}
        graph_paths: List[List[Dict[str, Any]]] = []
        agg_result: Optional[TemplateResult] = None
        seen_calls: Set[Tuple[Any, ...]] = set()
        observations: List[str] = []
        tool_trace: List[Dict[str, Any]] = []

        def add_chunk(ch: RetrievedChunk) -> None:
            prev = chunk_buf.get(ch.chunk_id)
            if prev is None or ch.score > prev.score:
                chunk_buf[ch.chunk_id] = ch

        for step_idx in range(1, self.max_steps + 1):
            try:
                step = self._next_step(question, "\n\n".join(observations[-4:]), step_idx)
            except AllModelsExhaustedError:
                raise
            except Exception as exc:
                if not observations:
                    raise
                tool_trace.append({"step": step_idx, "action": "error", "error": str(exc)})
                break

            call_sig = (
                step.action,
                (step.query or "").strip().lower(),
                (step.entity_name or "").strip().lower(),
                (step.entity_a or "").strip().lower(),
                (step.entity_b or "").strip().lower(),
                (step.relation_type or "").strip().upper(),
                int(step.min_sources or 1),
            )
            if step.action == "finish":
                tool_trace.append({"step": step_idx, "action": "finish", "thought": step.thought})
                break

            if call_sig in seen_calls:
                obs = "Observation: Repeated identical tool call skipped; try another tool or choose finish."
                observations.append(f"Step {step_idx} ({step.action}): {obs}")
                tool_trace.append({"step": step_idx, "action": step.action, "duplicate": True})
                continue
            seen_calls.add(call_sig)

            obs_lines: List[str] = []
            if step.action == "vector_search":
                q_str = (step.query or question).strip()
                hits = self.vectors.search_hybrid_reranked(q_str, top_k=3, candidate_k=12, reranker=self.reranker)
                for h in hits:
                    add_chunk(h)
                    snippet = re.sub(r"\s+", " ", h.raw_text).strip()[:650]
                    obs_lines.append(f"[{h.chunk_id} | {h.paper_id} | {h.score:.3f}] {snippet}")
                if not obs_lines:
                    obs_lines.append("No matching vector passages found.")

            elif step.action == "graph_neighbors":
                eid = self._resolve_one_entity(step.entity_name)
                if not eid:
                    obs_lines.append(f"Entity {step.entity_name!r} was not found in the Neo4j graph.")
                else:
                    nbrs = self.graph.neighbors(eid)[:10]
                    chunk_ids: List[str] = []
                    for n in nbrs:
                        v = verbalize_hop(n)
                        obs_lines.append(v.text)
                        for cid in v.chunk_ids[:2]:
                            if cid not in chunk_ids:
                                chunk_ids.append(cid)
                        graph_paths.append([n])
                    if chunk_ids:
                        from dataclasses import replace

                        for ch in self.vectors.fetch_chunks_by_ids(chunk_ids[:3]):
                            add_chunk(replace(ch, score=0.72, mode="react_graph"))
                    if not obs_lines:
                        obs_lines.append(f"No semantic neighbor edges found for {eid}.")

            elif step.action == "graph_bridge_path":
                ea = self._resolve_one_entity(step.entity_a)
                eb = self._resolve_one_entity(step.entity_b)
                if not ea or not eb:
                    obs_lines.append(f"Could not resolve both bridge entities ({step.entity_a!r} -> {ea}, {step.entity_b!r} -> {eb}).")
                else:
                    tres = self.catalog.run(
                        self.graph,
                        CypherTemplateId.T4_BRIDGE_PATH_2_TO_3_HOP,
                        {"entity_a_id": ea, "entity_b_id": eb},
                        query=question,
                    )
                    graph_paths.extend(tres.paths[:3])
                    from dataclasses import replace

                    for p in tres.paths[:3]:
                        obs_lines.append(" -> ".join(f"{h['source']} -[{h['relation_type']}]-> {h['target']}" for h in p))
                    if tres.source_chunk_ids:
                        for ch in self.vectors.fetch_chunks_by_ids(tres.source_chunk_ids[:3]):
                            add_chunk(replace(ch, score=0.78, mode="react_bridge"))
                    if not obs_lines:
                        obs_lines.append(f"No 1..3-hop path found between {ea} and {eb}.")

            elif step.action == "graph_aggregate":
                rel = (step.relation_type or "ADOPTS_COMPONENT").strip().upper()
                if rel not in _ALLOWED_AGG_RELS:
                    obs_lines.append(f"Unsupported relation_type {rel!r}; choose one of {_ALLOWED_AGG_RELS}.")
                else:
                    params: Dict[str, Any] = {
                        "relation_type": rel,
                        "min_sources": max(1, int(step.min_sources or 1)),
                    }
                    anchor = self._resolve_one_entity(step.entity_name)
                    if anchor:
                        params["anchor_entity_id"] = anchor
                    try:
                        validated = validate_params(CypherTemplateId.T5_CORPUS_AGGREGATION, params)
                        tres = self.catalog.run(self.graph, CypherTemplateId.T5_CORPUS_AGGREGATION, validated, query=question)
                        agg_result = tres
                        for agg in tres.aggregates[:12]:
                            obs_lines.append(f"{agg.get('target_name') or agg.get('target')}: count={agg.get('count')}")
                        from dataclasses import replace

                        if tres.source_chunk_ids:
                            for ch in self.vectors.fetch_chunks_by_ids(tres.source_chunk_ids[:4]):
                                add_chunk(replace(ch, score=0.75, mode="react_agg"))
                        if not obs_lines:
                            obs_lines.append(f"No aggregates found for relation {rel}.")
                    except Exception as exc:
                        obs_lines.append(f"Aggregate query failed: {exc}")

            obs_text = "\n".join(obs_lines[:10])
            observations.append(f"Step {step_idx} ({step.action}):\n{obs_text}")
            tool_trace.append({
                "step": step_idx,
                "action": step.action,
                "thought": step.thought,
                "observation_preview": obs_text[:200],
            })

        ranked_chunks = sorted(chunk_buf.values(), key=lambda c: (-c.score, c.chunk_id))[: self.max_passages]
        tpl_res: Optional[TemplateResult] = None
        if agg_result is not None and agg_result.aggregates:
            tpl_res = agg_result
        elif graph_paths:
            tpl_res = TemplateResult(
                template_id=CypherTemplateId.T6_DYNAMIC_SUBGRAPH_FALLBACK,
                params={"seed_entity_ids": []},
                paths=graph_paths[:6],
            )

        res = RetrievalResult(
            decision=_static_decision(
                question,
                RouteType.HYBRID_PARALLEL if tpl_res is not None else RouteType.VECTOR_ONLY,
                self.step_model,
                template_id=tpl_res.template_id if tpl_res is not None else None,
            ),
            template_result=tpl_res,
            vector_chunks=ranked_chunks,
            turns_used=len(tool_trace),
            pipeline_trace={"react": {"steps_taken": len(tool_trace), "tool_trace": tool_trace}},
        )
        return res

    def run(self, question: str) -> Tuple[RetrievalResult, GroundedAnswer]:
        res = self.retrieve(question)
        return res, self.synthesizer.synthesize(question, res)


# ---------------------------------------------------------------------------
# S4: ArchGraph-RAG Live Adapter
# ---------------------------------------------------------------------------


class ArchGraphLiveAdapter:
    key = "S4_ARCHGRAPH"
    label = "ArchGraph-RAG (Ours)"

    def __init__(self, rag_service: Any, graph_top_k: int = 3, vector_top_k: int = 3) -> None:
        self.service = rag_service
        self.graph_top_k = graph_top_k
        self.vector_top_k = vector_top_k

    def run(self, question: str) -> Tuple[RetrievalResult, GroundedAnswer]:
        res = self.service.engine.retrieve(question, graph_top_k=self.graph_top_k, vector_top_k=self.vector_top_k)
        ans = self.service.synthesizer.synthesize(question, res)
        return res, ans


__all__ = [
    "ArchGraphLiveAdapter",
    "HippoRAG2Baseline",
    "LiveHybridVectorBaseline",
    "ReActAgenticGraphRAG",
]

"""GraphVectorEngine: runs the routed Cypher template, the vector lane, endpoint bridging, PPR, path ranking, the evidence-gap loop and the optional context-selection steps, producing a RetrievalResult."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence
import logging
import time

from src.retrieval.cypher_templates import CypherTemplateCatalog, CypherTemplateId, TemplateResult, verbalize_hop
from src.retrieval.evidence_gap import EvidenceGapRefiner, _canonical_terms, split_question_clauses
from src.retrieval.ppr import PersonalizedPageRankRetriever
from src.retrieval.router import QueryRouter
from src.retrieval.routing_models import RouteType, RoutingDecision, _PREFIX_TYPES
from src.stores.pgvector_store import CrossEncoderReranker, RetrievedChunk, SearchFilters, TokenInteractionReranker
from src.stores.reranker import tokenize


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


@dataclass
class RetrievalResult:
    decision: RoutingDecision
    template_result: Optional[TemplateResult] = None
    supporting_chunks: List[RetrievedChunk] = field(default_factory=list)  # graph-backed, cross-encoder ranked
    vector_chunks: List[RetrievedChunk] = field(default_factory=list)
    evidence_gap_triggered: bool = False
    gap_query: Optional[str] = None
    turns_used: int = 1
    ppr_paths_added: int = 0
    pipeline_trace: Dict[str, Any] = field(default_factory=dict)
    vector_stage_trace: Optional[Any] = None

    @property
    def context_chunk_ids(self) -> List[str]:
        return list(dict.fromkeys([c.chunk_id for c in self.supporting_chunks] + [c.chunk_id for c in self.vector_chunks]))


class GraphVectorEngine:
    """Runs the routed template(s) plus the vector channel and selects graph-supporting chunks.

    Fix #2: the vector channel runs on every in-scope route (graph routes included), and weak T1-T5
    results cascade into T6 over all resolved entities. Fix #3: supporting chunks are selected per hop
    along the best-ranked paths before any global fill, so one hop's chunks cannot crowd out the others.
    """

    CASCADE_FROM = (CypherTemplateId.T1_COMPONENT_LINEAGE, CypherTemplateId.T2_MODEL_ARCHITECTURE_DIFF,
                    CypherTemplateId.T3_BOTTLENECK_SOLVERS, CypherTemplateId.T4_BRIDGE_PATH_2_TO_3_HOP)

    def __init__(
        self,
        router: QueryRouter,
        reranker: Optional[CrossEncoderReranker] = None,
        catalog: Optional[CypherTemplateCatalog] = None,
        enable_ppr: bool = True,
        enable_evidence_gap: bool = True,
        enable_diverse_path_selection: bool = False,
        ppr_retriever: Optional[PersonalizedPageRankRetriever] = None,
        gap_refiner: Optional[EvidenceGapRefiner] = None,
        unified_rerank: bool = False,
        graph_pool_k: int = 8,
        final_k: int = 6,
        vector_candidate_k: Optional[int] = None,
        vector_use_question: bool = False,
        coverage_selector: Optional[Any] = None,
        path_pool: bool = False,
        bridge_resolver: Optional[Any] = None,
        bridge_slots: int = 2,
        bridge_rerank: bool = False,
        pool_rerank: bool = False,
        pool_vector_k: int = 20,
        mention_expander: Optional[Any] = None,
        expansion_k: int = 10,
        expansion_seeds: int = 6,
    ) -> None:
        # pool_rerank: the final reranker sees the FULL first-stage vector pool (`pool_vector_k` RRF hits), the graph
        # lane, and (with `mention_expander`) up to `expansion_k` chunks reached from the top `expansion_seeds`
        # passages through rare shared entity mentions, each tagged with the linking entity. One reranker call
        # picks the best `final_k`. Takes precedence over unified_rerank. See src/retrieval/mention_expansion.py.
        self.pool_rerank = pool_rerank
        self.pool_vector_k = pool_vector_k
        self.mention_expander = mention_expander
        self.expansion_k = expansion_k
        self.expansion_seeds = expansion_seeds
        # unified_rerank: graph-lane candidates (graph_pool_k) and vector-lane candidates are scored together by
        # the vector store's reranker in ONE call and the best `final_k` kept. Without it, graph chunks are
        # ranked by a local lexical scorer and their scores are max-normalised to 1.0, so they always outrank
        # vector chunks in the merge regardless of relevance.
        # vector_candidate_k: first-stage (RRF) depth fed to the vector lane's reranker.
        self.unified_rerank = unified_rerank
        self.graph_pool_k = graph_pool_k
        self.final_k = final_k
        self.vector_candidate_k = vector_candidate_k
        self.vector_use_question = vector_use_question  # search with the user question, not the router rewrite
        # coverage_selector (src/retrieval/evidence_selector.py): when set, the final passages are chosen by one
        # LLM call that must cover every part of the question, from the first-stage vector candidates plus the
        # graph candidates, with the selected graph paths given as hints. Takes precedence over unified_rerank.
        self.coverage_selector = coverage_selector
        # path_pool: add EVERY chunk cited by the top-3 selected graph paths (up to 12, in hop order) to the final
        # candidate pool, instead of only the 8 the lexical scorer picks, so the final selector/reranker decides.
        self.path_pool = path_pool
        # bridge_resolver (src/retrieval/bridge_resolver.py): after the first retrieval pass, one LLM call decides
        # whether the passages cover every part of the question; if not it names the missing bridge entity as 1-2
        # search queries, and the best hits of a second search take `bridge_slots` of the final passage slots.
        self.bridge_resolver = bridge_resolver
        self.bridge_slots = bridge_slots
        # bridge_rerank: instead of giving the earliest second-search hits `bridge_slots` reserved slots, rerank
        # current passages + second-search hits together against the question plus the named missing fact.
        self.bridge_rerank = bridge_rerank
        self.router = router
        self.reranker = reranker or TokenInteractionReranker()
        self.catalog = catalog or CypherTemplateCatalog(reranker=self.reranker)
        self.enable_ppr = enable_ppr
        self.enable_evidence_gap = enable_evidence_gap
        self.enable_diverse_path_selection = enable_diverse_path_selection
        self.ppr_retriever = ppr_retriever or PersonalizedPageRankRetriever()
        self.gap_refiner = gap_refiner or EvidenceGapRefiner()

    # -- helpers & template execution ---------------------------------------

    def _entity_meta(self, eid: str) -> Dict[str, str]:
        if hasattr(self.router, "_entity_meta"):
            return self.router._entity_meta(eid)
        node = getattr(getattr(self.router, "resolver", None), "nodes", {}).get(eid)
        if node is not None:
            return {"entity_id": eid, "canonical_name": node.canonical_name, "entity_type": node.entity_type.value}
        props = getattr(getattr(self.router, "graph", None), "nodes", {}).get(eid, {})
        prefix = str(eid).split("::", 1)[0]
        return {
            "entity_id": eid,
            "canonical_name": props.get("canonical_name") or props.get("title") or eid,
            "entity_type": props.get("entity_type") or _PREFIX_TYPES.get(prefix, prefix),
        }

    def _bound_entities(self, tid: Optional[CypherTemplateId], params: Dict[str, Any]) -> List[Dict[str, str]]:
        if tid is None or not params:
            return []
        bound: List[Dict[str, str]] = []
        for slot in ("root_entity_id", "model_a_id", "model_b_id", "bottleneck_id",
                     "entity_a_id", "entity_b_id", "anchor_entity_id"):
            val = params.get(slot)
            if isinstance(val, str) and val:
                bound.append({"slot": slot, **self._entity_meta(val)})
        for eid in params.get("seed_entity_ids") or ():
            if isinstance(eid, str) and eid:
                bound.append({"slot": "seed_entity_ids", **self._entity_meta(eid)})
        return bound

    @staticmethod
    def _path_nodes(paths: Sequence[Sequence[Dict[str, Any]]]) -> set:
        return {n for p in paths for h in p for n in (h["source"], h["target"])}

    def _is_weak(self, result: TemplateResult, ids: Sequence[str]) -> bool:
        if not result.paths:
            return True
        covered = self._path_nodes(result.paths)
        return any(e not in covered for e in ids if not e.startswith("paper::"))

    def _run_templates_traced(
        self, d: RoutingDecision, query: str
    ) -> tuple[Optional[TemplateResult], Dict[str, Any], Optional[Dict[str, Any]]]:
        t0 = time.perf_counter()
        graph = self.router.graph
        result = self.catalog.run(graph, d.cypher_template_id, d.template_params, query=query)
        raw_paths_count = len(result.paths)
        cascaded_t6 = False
        cascade_paths_added = 0
        reason = f"executed {d.cypher_template_id.value}"
        t6 = CypherTemplateId.T6_DYNAMIC_SUBGRAPH_FALLBACK
        if d.cypher_template_id in self.CASCADE_FROM and self._is_weak(result, d.resolved_entity_ids):
            seeds = [e for e in d.resolved_entity_ids if not e.startswith("paper::")] or list(d.resolved_entity_ids)
            if seeds:
                extra = self.catalog.run(graph, t6, {"seed_entity_ids": seeds}, query=query)
                seen = {tuple((h["source"], h["relation_type"], h["target"]) for h in p) for p in result.paths}
                new_paths = [p for p in extra.paths if tuple((h["source"], h["relation_type"], h["target"]) for h in p) not in seen]
                result.paths += new_paths
                cascaded_t6 = True
                cascade_paths_added = len(new_paths)
                d.cascade_template_ids.append(t6)
                reason = f"{d.cypher_template_id.value.split('_')[0]} weak -> cascaded T6 over {seeds}"
                d.fallback_reasons.append(reason)
        elif d.cypher_template_id == CypherTemplateId.T5_CORPUS_AGGREGATION and not result.paths:
            seeds = [e for e in d.resolved_entity_ids if not e.startswith("paper::")]
            if not seeds:
                hits = self.router.vectors.search_hybrid_reranked(query, top_k=5, filters=d.metadata_filters or None)
                seeds = list(dict.fromkeys(e for h in hits for e in h.entity_ids if graph.has_entity(e)))
            if seeds:
                result = self.catalog.run(graph, t6, {"seed_entity_ids": seeds}, query=query)
                cascaded_t6 = True
                cascade_paths_added = len(result.paths)
                d.cascade_template_ids.append(t6)
                reason = "T5 empty -> cascaded T6"
                d.fallback_reasons.append(reason)
        cypher_ms = (time.perf_counter() - t0) * 1000
        initial_rank_trace: Optional[Dict[str, Any]] = None
        if result.template_id != t6 and result.paths:
            initial_rank_trace = self._rank_paths(result, query, resolved_entity_ids=d.resolved_entity_ids)
        trace = {
            "ran": True,
            "latency_ms": round(cypher_ms, 3),
            "template_id": d.cypher_template_id.value if d.cypher_template_id else None,
            "bound_entities": self._bound_entities(d.cypher_template_id, d.template_params),
            "raw_paths_count": raw_paths_count,
            "cascaded_t6": cascaded_t6,
            "cascade_paths_added": cascade_paths_added,
            "reason": reason,
        }
        return result, trace, initial_rank_trace

    def run_templates(self, d: RoutingDecision, query: str) -> Optional[TemplateResult]:
        result, _, _ = self._run_templates_traced(d, query)
        return result

    HOP_GAIN_FRACTION = 0.25

    def _rank_paths(
        self,
        result: TemplateResult,
        query: str,
        resolved_entity_ids: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Order paths by query coverage net of hop tax, then apply greedy diversity-aware top-3 selection.

        Base score: score(path) = coverage(path) - lambda * (hops - 1), lambda = 25% of best 1-hop score.
        When `enable_diverse_path_selection=True`, selects up to 3 paths from the top-15 pool maximizing:
            norm_base_score + 0.25 * uncovered_resolved_entity_ratio
            + 0.15 * uncovered_question_clause_term_ratio - 0.30 * max_edge_jaccard - 0.20 * max_chunk_jaccard
        placing the selected top-3 first followed by the remaining paths.
        """
        t0 = time.perf_counter()
        if not result.paths:
            return {
                "latency_ms": 0.0,
                "candidate_paths": 0,
                "diverse_selection_enabled": self.enable_diverse_path_selection,
                "selected_paths": 0,
                "unique_entities_covered": 0,
                "top_paths": [],
            }
        texts = [" ".join(verbalize_hop(h) for h in p) for p in result.paths]
        raw = self.reranker.score(query, texts)
        one_hop = [s for s, p in zip(raw, result.paths) if len(p) == 1] or raw
        lam = self.HOP_GAIN_FRACTION * max(max(one_hop), 1e-9)
        scores = [float(s - lam * (len(p) - 1)) for s, p in zip(raw, result.paths)]
        sorted_indices = sorted(range(len(texts)), key=lambda i: (-scores[i], len(result.paths[i]), i))

        gains: Dict[int, float] = {}
        top_candidates = sorted_indices[:15]
        s_max = max((scores[i] for i in top_candidates), default=0.0)
        pool = [i for i in top_candidates if scores[i] >= 0.35 * s_max and scores[i] > 0] if s_max > 0 else []
        if self.enable_diverse_path_selection and s_max > 0 and len(pool) > 1:
            norm_base = {i: scores[i] / s_max for i in pool}
            target_entities = {e for e in resolved_entity_ids if not str(e).startswith("paper::")} or set(resolved_entity_ids)
            clauses = split_question_clauses(query or "")
            clause_terms = {
                t for cl in clauses for t in (_canonical_terms(cl, drop_generic=True) or tokenize(cl))
            } or set(tokenize(query or ""))

            path_entities = {i: {n for h in result.paths[i] for n in (h["source"], h["target"])} for i in pool}
            path_edges = {
                i: {(h["source"], h["relation_type"], h["target"]) for h in result.paths[i]}
                for i in pool
            }
            path_chunks = {
                i: {cid for h in result.paths[i] for cid in (h.get("source_chunk_ids") or [])}
                for i in pool
            }
            path_terms = {
                i: set(_canonical_terms(texts[i], drop_generic=False)) | set(tokenize(texts[i]))
                for i in pool
            }

            selected: List[int] = []
            covered_entities: set = set()
            covered_terms: set = set()
            for _ in range(min(3, len(pool))):
                best_i: Optional[int] = None
                best_key = (-float("inf"), -float("inf"), 0, 0)
                best_gain = 0.0
                for i in pool:
                    if i in selected:
                        continue
                    ent_ratio = (
                        len((path_entities[i] & target_entities) - covered_entities) / len(target_entities)
                        if target_entities else 0.0
                    )
                    term_ratio = (
                        len((path_terms[i] & clause_terms) - covered_terms) / len(clause_terms)
                        if clause_terms else 0.0
                    )
                    edge_jac = max(
                        (
                            len(path_edges[i] & path_edges[j]) / len(path_edges[i] | path_edges[j])
                            for j in selected
                            if path_edges[i] | path_edges[j]
                        ),
                        default=0.0,
                    )
                    chunk_jac = max(
                        (
                            len(path_chunks[i] & path_chunks[j]) / len(path_chunks[i] | path_chunks[j])
                            for j in selected
                            if path_chunks[i] | path_chunks[j]
                        ),
                        default=0.0,
                    )
                    div_gain = 0.20 * ent_ratio + 0.12 * term_ratio - 0.20 * edge_jac - 0.15 * chunk_jac
                    total = norm_base[i] + div_gain
                    key = (total, scores[i], -len(result.paths[i]), -i)
                    if key > best_key:
                        best_key = key
                        best_i = i
                        best_gain = div_gain
                if best_i is None:
                    break
                selected.append(best_i)
                gains[best_i] = best_gain
                covered_entities |= path_entities[best_i] & target_entities
                covered_terms |= path_terms[best_i] & clause_terms
            selected_set = set(selected)
            order = selected + [i for i in sorted_indices if i not in selected_set]
        else:
            order = sorted_indices
            gains = {i: 0.0 for i in order[:3]}

        result.paths = [result.paths[i] for i in order]
        result.hop_scores = [float(scores[i]) for i in order]
        rank_ms = (time.perf_counter() - t0) * 1000
        selected_count = min(3, len(result.paths))
        return {
            "latency_ms": round(rank_ms, 3),
            "candidate_paths": len(result.paths),
            "diverse_selection_enabled": self.enable_diverse_path_selection,
            "selected_paths": selected_count,
            "unique_entities_covered": len(self._path_nodes(result.paths[:selected_count])),
            "top_paths": [
                {
                    "rank": r,
                    "hops": len(result.paths[r - 1]),
                    "score": round(float(scores[orig]), 4),
                    "diversity_gain": round(float(gains.get(orig, 0.0)), 4),
                }
                for r, orig in enumerate(order[:3], start=1)
            ],
        }

    # -- supporting chunk selection -----------------------------------------

    def _select_supporting_chunks_traced(
        self,
        question: str,
        result: Optional[TemplateResult],
        top_k: int,
        max_paths: int = 3,
    ) -> tuple[List[RetrievedChunk], Dict[str, Any]]:
        """Per-hop stratified selection with fetch & rerank telemetry."""
        if result is None or not result.paths:
            return [], {
                "ran": False,
                "latency_ms": 0.0,
                "unique_candidate_chunk_ids": 0,
                "fetched_count": 0,
                "kept_count": 0,
            }
        t0 = time.perf_counter()
        cand_chunk_ids = result.source_chunk_ids
        chunks = {c.chunk_id: c for c in self.router.vectors.fetch_chunks_by_ids(cand_chunk_ids)}
        if not chunks:
            return [], {
                "ran": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                "unique_candidate_chunk_ids": len(cand_chunk_ids),
                "fetched_count": 0,
                "kept_count": 0,
            }
        ids = list(chunks)
        texts = [chunks[c].context_prefixed_text for c in ids]
        global_scores = dict(zip(ids, self.reranker.score(question, texts)))
        selected: List[str] = []
        seen_hops = set()
        for path in result.paths[:max_paths]:
            for h in path:
                key = (h["source"], h["relation_type"], h["target"])
                cands = [c for c in h["source_chunk_ids"] if c in chunks]
                if key in seen_hops or not cands or len(selected) >= top_k:
                    continue
                seen_hops.add(key)
                if any(c in selected for c in cands):
                    continue  # this hop is already supported by a selected chunk
                hop_scores = dict(zip(ids, self.reranker.score(f"{question} {verbalize_hop(h)}", texts)))
                selected.append(max(cands, key=lambda c: (hop_scores[c], global_scores[c])))
        for c in sorted(ids, key=lambda c: -global_scores[c]):
            if len(selected) >= top_k:
                break
            if c not in selected:
                selected.append(c)
        ordered = sorted(selected, key=lambda c: -global_scores[c])
        kept = [
            replace(chunks[c], score=float(global_scores[c]), rank=r, mode=f"graph_support_stratified+{self.reranker.name}")
            for r, c in enumerate(ordered, start=1)
        ]
        return kept, {
            "ran": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            "unique_candidate_chunk_ids": len(cand_chunk_ids),
            "fetched_count": len(chunks),
            "kept_count": len(kept),
        }

    def select_supporting_chunks(self, question: str, result: Optional[TemplateResult], top_k: int,
                                 max_paths: int = 3) -> List[RetrievedChunk]:
        """Per-hop stratified selection.

        1. Walk the best-ranked paths in order; for each distinct hop take its single best chunk, scored
           against `question + verbalized hop` (so a hop's chunk is judged on the fact it must support).
        2. Fill any remaining slots by global score against the question.
        Output is ordered by global score.
        """
        kept, _ = self._select_supporting_chunks_traced(question, result, top_k, max_paths=max_paths)
        return kept

    def rank_supporting_chunks(self, query: str, chunk_ids: Sequence[str], top_k: int) -> List[RetrievedChunk]:
        """Unstratified variant (kept for callers that only have chunk ids): top_k by cross-encoder score."""
        chunks = self.router.vectors.fetch_chunks_by_ids(chunk_ids)
        if not chunks:
            return []
        scores = self.reranker.score(query, [c.context_prefixed_text for c in chunks])
        order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))[:top_k]
        return [replace(chunks[i], score=float(scores[i]), rank=r, mode=f"graph_support+{self.reranker.name}")
                for r, i in enumerate(order, start=1)]

    def _bridge_to_vector_endpoints_traced(
        self,
        d: RoutingDecision,
        result: TemplateResult,
        vector_chunks: Sequence[RetrievedChunk],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        graph = self.router.graph
        endpoints_a = [e for e in d.resolved_entity_ids if not e.startswith("paper::") and graph.has_entity(e)]
        if not endpoints_a:
            return {
                "status": "short_circuited",
                "reason": "no concrete Endpoint A entities",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                "endpoint_a": [],
                "endpoint_b": [],
                "paths_added": 0,
            }
        if not vector_chunks:
            return {
                "status": "short_circuited",
                "reason": "no vector chunks for Endpoint B",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                "endpoint_a": [self._entity_meta(e) for e in endpoints_a[:3]],
                "endpoint_b": [],
                "paths_added": 0,
            }
        endpoints_b: List[str] = []
        for vc in vector_chunks[:2]:
            for eid in vc.entity_ids:
                if (
                    not eid.startswith("paper::")
                    and eid not in endpoints_a
                    and eid not in endpoints_b
                    and graph.has_entity(eid)
                ):
                    endpoints_b.append(eid)
        if not endpoints_b:
            return {
                "status": "short_circuited",
                "reason": "no distinct Endpoint B entities in top-2 vector hits",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                "endpoint_a": [self._entity_meta(e) for e in endpoints_a[:3]],
                "endpoint_b": [],
                "paths_added": 0,
            }
        seen = {tuple((h["source"], h["relation_type"], h["target"]) for h in p) for p in result.paths}
        added = 0
        used_a = endpoints_a[:3]
        used_b = endpoints_b[:4]
        for a in used_a:
            for b in used_b:
                bridge = self.catalog.run(
                    graph,
                    CypherTemplateId.T4_BRIDGE_PATH_2_TO_3_HOP,
                    {"entity_a_id": a, "entity_b_id": b, "limit": 10},
                )
                for p in bridge.paths:
                    sig = tuple((h["source"], h["relation_type"], h["target"]) for h in p)
                    if sig not in seen:
                        seen.add(sig)
                        result.paths.append(p)
                        added += 1
        if added:
            d.fallback_reasons.append(
                f"bridged {len(endpoints_a)} question endpoint(s) <-> {len(endpoints_b)} vector endpoint(s) (+{added} bridge paths)"
            )
        return {
            "status": "ran",
            "reason": f"bridged {len(used_a)}x{len(used_b)} endpoint pairs",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            "endpoint_a": [self._entity_meta(e) for e in used_a],
            "endpoint_b": [self._entity_meta(e) for e in used_b],
            "paths_added": added,
        }

    def _bridge_to_vector_endpoints(
        self,
        d: RoutingDecision,
        result: TemplateResult,
        vector_chunks: Sequence[RetrievedChunk],
    ) -> None:
        """Goal-directed endpoint bridging: connect explicit question entities (Endpoint A)
        to semantic entities discovered in the top vector chunks (Endpoint B) via 1..3 hop
        shortest paths so intermediate bridge edges with lower standalone lexical overlap
        are preserved."""
        self._bridge_to_vector_endpoints_traced(d, result, vector_chunks)

    def _ppr_endpoints(
        self,
        d: RoutingDecision,
        vector_chunks: Sequence[RetrievedChunk],
        extra_seeds: Sequence[str] = (),
    ) -> tuple[List[str], List[str]]:
        graph = self.router.graph
        raw_a = list(d.resolved_entity_ids) + list(extra_seeds)
        if not any(not str(e).startswith("paper::") for e in raw_a):
            raw_a += list(d.template_params.get("seed_entity_ids") or ())
        endpoint_a = list(dict.fromkeys(e for e in raw_a if graph.has_entity(e)))
        endpoint_b = list(
            dict.fromkeys(
                eid
                for vc in vector_chunks[:3]
                for eid in vc.entity_ids
                if eid not in endpoint_a and graph.has_entity(eid)
            )
        )
        return endpoint_a, endpoint_b

    def _expand_with_ppr_traced(
        self,
        d: RoutingDecision,
        result: TemplateResult,
        vector_chunks: Sequence[RetrievedChunk],
        extra_seeds: Sequence[str] = (),
        top_k: int = 5,
    ) -> tuple[int, Dict[str, Any]]:
        t0 = time.perf_counter()
        alpha = float(getattr(self.ppr_retriever, "alpha", 0.85))
        endpoint_a, endpoint_b = self._ppr_endpoints(d, vector_chunks, extra_seeds=extra_seeds)
        if not endpoint_a and not endpoint_b:
            return 0, {
                "status": "short_circuited",
                "reason": "no seed endpoints",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                "alpha": alpha,
                "seed_a_count": 0,
                "seed_b_count": 0,
                "top_heatmap_nodes": [],
                "paths_added": 0,
            }
        ppr_paths = self.ppr_retriever.retrieve_paths(
            self.router.graph,
            endpoint_a=endpoint_a,
            endpoint_b=endpoint_b,
            top_k=top_k,
            max_hops=2,
        )
        top_heatmap_nodes: List[Dict[str, Any]] = []
        if hasattr(self.ppr_retriever, "score_nodes"):
            try:
                node_scores = self.ppr_retriever.score_nodes(
                    self.router.graph,
                    endpoint_a=endpoint_a,
                    endpoint_b=endpoint_b,
                )
                top_heatmap_nodes = [
                    {**self._entity_meta(eid), "score": round(float(sc), 6)}
                    for eid, sc in sorted(node_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
                    if sc > 0.0
                ]
            except Exception as exc:
                logger.warning("Failed to compute PPR heatmap nodes: %s", exc)
        added = 0
        if ppr_paths:
            seen_paths = {tuple((h["source"], h["relation_type"], h["target"]) for h in p) for p in result.paths}
            seen_edges = {edge for sig in seen_paths for edge in sig}
            existing_edge_sets = [set(sig) for sig in seen_paths]
            for path in ppr_paths:
                sig = tuple((h["source"], h["relation_type"], h["target"]) for h in path)
                if sig in seen_paths:
                    continue
                if len(path) == 1 and sig[0] in seen_edges:
                    continue
                if len(path) > 1 and any(set(sig) <= eset for eset in existing_edge_sets):
                    continue
                seen_paths.add(sig)
                seen_edges.update(sig)
                existing_edge_sets.append(set(sig))
                result.paths.append(path)
                added += 1
            if added:
                d.fallback_reasons.append(f"PPR expanded +{added} path(s)")
        return added, {
            "status": "ran",
            "reason": f"alpha={alpha}, +{added} path(s)",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            "alpha": alpha,
            "seed_a_count": len(endpoint_a),
            "seed_b_count": len(endpoint_b),
            "top_heatmap_nodes": top_heatmap_nodes,
            "paths_added": added,
        }

    def _expand_with_ppr(
        self,
        d: RoutingDecision,
        result: TemplateResult,
        vector_chunks: Sequence[RetrievedChunk],
        extra_seeds: Sequence[str] = (),
        top_k: int = 5,
    ) -> int:
        added, _ = self._expand_with_ppr_traced(d, result, vector_chunks, extra_seeds=extra_seeds, top_k=top_k)
        return added

    @staticmethod
    def _merge_vector_chunks(
        pass1: Sequence[RetrievedChunk],
        pass2: Sequence[RetrievedChunk],
        max_chunks: int,
    ) -> List[RetrievedChunk]:
        if not pass2:
            return list(pass1)
        by_id: Dict[str, RetrievedChunk] = {c.chunk_id: c for c in pass1}
        p1_max = max((c.score for c in pass1), default=0.0)
        p2_max = max((c.score for c in pass2), default=0.0)
        scale = (p1_max / p2_max * 0.9) if (p1_max > 0 and p2_max > 0) else 1.0
        for ch in pass2:
            if ch.chunk_id in by_id:
                continue
            scaled_score = float(ch.score) * scale if ch.score > 0 else float(ch.score)
            by_id[ch.chunk_id] = replace(
                ch,
                score=scaled_score,
                mode=f"{ch.mode}+pass2" if ch.mode else "pass2",
            )
        merged = sorted(by_id.values(), key=lambda c: (-c.score, c.rank, c.chunk_id))[:max_chunks]
        return [replace(c, rank=i) for i, c in enumerate(merged, start=1)]

    @staticmethod
    def _flow_pattern(d: RoutingDecision, res: RetrievalResult) -> Dict[str, Any]:
        if d.route == RouteType.OUT_OF_SCOPE:
            return {"id": 6, "total": 6, "code": "REFUSAL_SHORT_CIRCUIT", "label": "Refusal Short-Circuit"}
        if d.cypher_template_id is None:
            return {"id": 5, "total": 6, "code": "VECTOR_ONLY_FAST", "label": "Vector-Only Fast Path"}
        if (
            d.cypher_template_id == CypherTemplateId.T5_CORPUS_AGGREGATION
            and CypherTemplateId.T6_DYNAMIC_SUBGRAPH_FALLBACK not in d.cascade_template_ids
        ):
            return {"id": 4, "total": 6, "code": "AGGREGATION_SHORT_CIRCUIT", "label": "T5 Aggregation (Short-Circuited)"}
        if res.evidence_gap_triggered:
            return {"id": 2, "total": 6, "code": "HYBRID_TWO_TURN", "label": "Bounded 2-Turn Evidence-Gap Re-Flow"}
        if d.vector_seeded:
            return {"id": 3, "total": 6, "code": "VECTOR_SEEDED_T6", "label": "Vector-Seeded T6 Entry"}
        return {"id": 1, "total": 6, "code": "HYBRID_DIRECT", "label": "Full Hybrid Graph + Vector (1-Turn)"}

    def retrieve(self, question: str, graph_top_k: int = 3, vector_top_k: int = 3) -> RetrievalResult:
        d = self.router.route(question)
        res = RetrievalResult(decision=d)
        rt = dict(d.routing_trace or {})
        res_ents = list(d.resolved_entities) or [
            {**self._entity_meta(eid), "tier": "TIER_1_ALIAS", "phrase": self._entity_meta(eid)["canonical_name"], "score": 1.0}
            for eid in d.resolved_entity_ids
        ]
        er_trace = rt.get("entity_resolution") or {
            "latency_ms": 0.0,
            "tier1_count": sum(1 for e in res_ents if str(e.get("tier", "")).startswith("TIER_1")),
            "tier2_count": sum(1 for e in res_ents if str(e.get("tier", "")).startswith("TIER_2")),
            "tier3_count": sum(1 for e in res_ents if str(e.get("tier", "")).startswith("TIER_3")),
            "paper_expansions": sum(1 for e in res_ents if "PAPER_INTRODUCES" in str(e.get("tier", ""))),
            "resolved_entities": res_ents,
        }
        routing_trace = rt.get("routing") or {
            "latency_ms": round(float(d.latency_ms), 3),
            "router_model": d.router_model,
            "route": d.route.value,
            "original_route": d.original_route.value,
            "query_intent": d.query_intent.value,
            "confidence": d.confidence,
            "template_assigned_by": d.template_assigned_by,
            "cypher_template_id": d.cypher_template_id.value if d.cypher_template_id else None,
            "refused_at": ("subject_gate" if d.unverified_subjects else ("router_llm" if d.route == RouteType.OUT_OF_SCOPE else None)),
            "unverified_subjects": list(d.unverified_subjects),
            "structural_upgrade": d.structural_upgrade,
            "structural_signals": list(d.structural_signals),
            "confidence_upgrade": d.fallback_triggered,
        }
        vs_trace = rt.get("vector_seeded_entry") or {
            "triggered": bool(d.vector_seeded),
            "reason": "vector-seeded graph entry" if d.vector_seeded else "",
            "borrowed_entities": [self._entity_meta(e) for e in (d.template_params.get("seed_entity_ids") or [])] if d.vector_seeded else [],
        }

        alpha = float(getattr(self.ppr_retriever, "alpha", 0.85))
        if d.route == RouteType.OUT_OF_SCOPE:
            res.pipeline_trace = {
                "flow_pattern": self._flow_pattern(d, res),
                "entity_resolution": er_trace,
                "routing": routing_trace,
                "vector_pass1": {"latency_ms": 0.0, "ran": False, "query": None, "top_k_count": 0, "endpoint_b_entities": []},
                "vector_seeded_entry": vs_trace,
                "cypher_template": {"ran": False, "latency_ms": 0.0, "template_id": None, "bound_entities": [], "raw_paths_count": 0, "cascaded_t6": False, "cascade_paths_added": 0, "reason": "OUT_OF_SCOPE refusal"},
                "endpoint_bridging": {"status": "skipped", "reason": "OUT_OF_SCOPE refusal", "latency_ms": 0.0, "endpoint_a": [], "endpoint_b": [], "paths_added": 0},
                "hipporag_ppr": {"status": "skipped", "reason": "OUT_OF_SCOPE refusal", "latency_ms": 0.0, "alpha": alpha, "seed_a_count": 0, "seed_b_count": 0, "top_heatmap_nodes": [], "paths_added": 0},
                "floor_short_circuit": {"triggered": True, "reason": "OUT_OF_SCOPE refusal"},
                "path_selection": {"latency_ms": 0.0, "candidate_paths": 0, "diverse_selection_enabled": self.enable_diverse_path_selection, "selected_paths": 0, "unique_entities_covered": 0, "top_paths": []},
                "graph_chunk_fetch": {"ran": False, "latency_ms": 0.0, "unique_candidate_chunk_ids": 0, "fetched_count": 0, "kept_count": 0},
                "evidence_gap": {"checked": False, "latency_ms": 0.0, "triggered": False, "reason": "out_of_scope", "missing_clauses": [], "missing_entities": [], "missing_symbols": [], "gap_query": None, "pass2_vector_ms": 0.0, "pass2_vector_new_chunks": 0, "pass2_ppr_ms": 0.0, "pass2_ppr_paths_added": 0, "pass2_graph_chunks_added": 0},
                "context_merge": {"vector_in": 0, "graph_in": 0, "duplicates_merged": 0, "final_count": 0},
            }
            return res

        # Run vector channel first so its top chunks provide semantic Endpoint B seeds for graph bridging.
        vec_query = question if self.vector_use_question else (d.vector_subquery or question)
        t_vp1 = time.perf_counter()
        stage_holder: Dict[str, Any] = {}
        if self.unified_rerank:
            graph_top_k = max(graph_top_k, self.graph_pool_k)
        depth_kw: Dict[str, Any] = (
            {"candidate_k": max(int(self.vector_candidate_k), vector_top_k)} if self.vector_candidate_k else {}
        )
        try:
            res.vector_chunks = self.router.vectors.search_hybrid_reranked(
                vec_query,
                top_k=vector_top_k,
                filters=d.metadata_filters or None,
                stage_trace=stage_holder,
                **depth_kw,
            )
        except TypeError:
            res.vector_chunks = self.router.vectors.search_hybrid_reranked(
                vec_query, top_k=vector_top_k, filters=d.metadata_filters or None, **depth_kw
            )
        res.vector_stage_trace = stage_holder.get("trace")
        vp1_ms = (time.perf_counter() - t_vp1) * 1000
        resolved_set = set(d.resolved_entity_ids)
        vp1_ep_b: List[Dict[str, str]] = []
        seen_ep_b: set = set()
        for vc in res.vector_chunks[:3]:
            for eid in vc.entity_ids:
                if not str(eid).startswith("paper::") and eid not in resolved_set and eid not in seen_ep_b and self.router.graph.has_entity(eid):
                    seen_ep_b.add(eid)
                    vp1_ep_b.append(self._entity_meta(eid))
        vector_pass1_trace = {
            "latency_ms": round(vp1_ms, 3),
            "ran": True,
            "query": vec_query,
            "top_k_count": len(res.vector_chunks),
            "endpoint_b_entities": vp1_ep_b,
        }

        cypher_trace: Dict[str, Any] = {
            "ran": False,
            "latency_ms": 0.0,
            "template_id": None,
            "bound_entities": [],
            "raw_paths_count": 0,
            "cascaded_t6": False,
            "cascade_paths_added": 0,
            "reason": "VECTOR_ONLY (no graph template)",
        }
        eb_trace: Dict[str, Any] = {
            "status": "skipped",
            "reason": "VECTOR_ONLY (no graph lane)",
            "latency_ms": 0.0,
            "endpoint_a": [],
            "endpoint_b": [],
            "paths_added": 0,
        }
        ppr_trace: Dict[str, Any] = {
            "status": "skipped",
            "reason": "VECTOR_ONLY (no graph lane)" if self.enable_ppr else "enable_ppr=False",
            "latency_ms": 0.0,
            "alpha": alpha,
            "seed_a_count": 0,
            "seed_b_count": 0,
            "top_heatmap_nodes": [],
            "paths_added": 0,
        }
        path_sel_trace: Dict[str, Any] = {
            "latency_ms": 0.0,
            "candidate_paths": 0,
            "diverse_selection_enabled": self.enable_diverse_path_selection,
            "selected_paths": 0,
            "unique_entities_covered": 0,
            "top_paths": [],
        }
        gcf_trace: Dict[str, Any] = {
            "ran": False,
            "latency_ms": 0.0,
            "unique_candidate_chunk_ids": 0,
            "fetched_count": 0,
            "kept_count": 0,
        }

        if d.cypher_template_id is not None:
            res.template_result, cypher_trace, init_ps = self._run_templates_traced(d, d.graph_subquery or question)
            if init_ps is not None:
                path_sel_trace = init_ps
            if res.template_result is not None and res.template_result.template_id != CypherTemplateId.T5_CORPUS_AGGREGATION:
                eb_trace = self._bridge_to_vector_endpoints_traced(d, res.template_result, res.vector_chunks)
                if self.enable_ppr:
                    ppr_added, ppr_trace = self._expand_with_ppr_traced(d, res.template_result, res.vector_chunks)
                    res.ppr_paths_added += ppr_added
                else:
                    ppr_trace["reason"] = "enable_ppr=False"
                if res.template_result.paths:
                    path_sel_trace = self._rank_paths(
                        res.template_result,
                        d.graph_subquery or question,
                        resolved_entity_ids=d.resolved_entity_ids,
                    )
            elif res.template_result is not None and res.template_result.template_id == CypherTemplateId.T5_CORPUS_AGGREGATION:
                eb_trace = {
                    "status": "short_circuited",
                    "reason": "T5_CORPUS_AGGREGATION skips endpoint bridging",
                    "latency_ms": 0.0,
                    "endpoint_a": [],
                    "endpoint_b": [],
                    "paths_added": 0,
                }
                ppr_trace = {
                    "status": "short_circuited",
                    "reason": "T5_CORPUS_AGGREGATION skips HippoRAG PPR",
                    "latency_ms": 0.0,
                    "alpha": alpha,
                    "seed_a_count": 0,
                    "seed_b_count": 0,
                    "top_heatmap_nodes": [],
                    "paths_added": 0,
                }
            res.supporting_chunks, gcf_trace = self._select_supporting_chunks_traced(
                question, res.template_result, graph_top_k
            )

        floor_triggered = eb_trace["status"] != "ran" and ppr_trace["status"] != "ran"
        if not floor_triggered:
            floor_reason = ""
        elif d.cypher_template_id is None:
            floor_reason = "VECTOR_ONLY (no graph lane)"
        elif (
            res.template_result is not None
            and res.template_result.template_id == CypherTemplateId.T5_CORPUS_AGGREGATION
        ):
            floor_reason = "T5_CORPUS_AGGREGATION bypassed Bridging & PPR"
        else:
            floor_reason = f"Bridging ({eb_trace['status']}) & PPR ({ppr_trace['status']}) bypassed"

        eg_trace: Dict[str, Any] = {
            "checked": False,
            "latency_ms": 0.0,
            "triggered": False,
            "reason": "enable_evidence_gap=False" if not self.enable_evidence_gap else "max_turns_reached",
            "missing_clauses": [],
            "missing_entities": [],
            "missing_symbols": [],
            "gap_query": None,
            "pass2_vector_ms": 0.0,
            "pass2_vector_new_chunks": 0,
            "pass2_ppr_ms": 0.0,
            "pass2_ppr_paths_added": 0,
            "pass2_graph_chunks_added": 0,
        }

        if self.enable_evidence_gap and res.turns_used < self.gap_refiner.max_turns:
            t_eg0 = time.perf_counter()
            resolver = getattr(self.router, "resolver", None)
            assessment = self.gap_refiner.assess(
                question=question,
                decision=d,
                pass1_chunks=list(res.vector_chunks) + list(res.supporting_chunks),
                template_result=res.template_result,
                resolver=resolver,
                current_turn=res.turns_used,
            )
            eg_trace.update({
                "checked": True,
                "reason": assessment.reason,
                "missing_clauses": list(assessment.missing_clauses),
                "missing_entities": list(assessment.missing_entities),
                "missing_symbols": list(assessment.missing_symbols),
            })
            if assessment.has_gap and assessment.gap_query:
                res.evidence_gap_triggered = True
                res.gap_query = assessment.gap_query
                res.turns_used = 2
                d.fallback_reasons.append(f"evidence-gap turn 2 ({assessment.reason})")

                pass1_ids = {c.chunk_id for c in res.vector_chunks} | {c.chunk_id for c in res.supporting_chunks}
                search_k = min(vector_top_k + len(pass1_ids), 15)
                t_p2v = time.perf_counter()
                pass2_cands = self.router.vectors.search_hybrid_reranked(
                    assessment.gap_query,
                    top_k=search_k,
                    filters=d.metadata_filters or None,
                )
                pass2_vec = [c for c in pass2_cands if c.chunk_id not in pass1_ids][:vector_top_k]
                p2v_ms = (time.perf_counter() - t_p2v) * 1000
                res.vector_chunks = self._merge_vector_chunks(
                    res.vector_chunks,
                    pass2_vec,
                    max_chunks=max(vector_top_k * 2, vector_top_k + 3),
                )

                p2p_ms = 0.0
                p2p_paths_added = 0
                p2_graph_chunks_added = 0
                if self.enable_ppr:
                    t_p2p = time.perf_counter()
                    if (
                        res.template_result is not None
                        and res.template_result.template_id != CypherTemplateId.T5_CORPUS_AGGREGATION
                    ):
                        added, _ = self._expand_with_ppr_traced(
                            d,
                            res.template_result,
                            pass2_vec or res.vector_chunks,
                            extra_seeds=assessment.gap_seed_entities,
                        )
                        res.ppr_paths_added += added
                        p2p_paths_added = added
                        if res.template_result.paths:
                            path_sel_trace = self._rank_paths(
                                res.template_result,
                                f"{d.graph_subquery or question} {assessment.gap_query}",
                                resolved_entity_ids=d.resolved_entity_ids,
                            )
                        new_cids = [c for c in res.template_result.source_chunk_ids if c not in pass1_ids]
                        if new_cids:
                            extra_sup = self.rank_supporting_chunks(assessment.gap_query, new_cids, top_k=graph_top_k)
                            p2_graph_chunks_added = len(extra_sup)
                            res.supporting_chunks = self._merge_vector_chunks(
                                res.supporting_chunks, extra_sup, max_chunks=graph_top_k
                            )
                    else:
                        endpoint_a, endpoint_b = self._ppr_endpoints(
                            d, pass2_vec or res.vector_chunks, extra_seeds=assessment.gap_seed_entities
                        )
                        if endpoint_a or endpoint_b:
                            ppr_paths = self.ppr_retriever.retrieve_paths(
                                self.router.graph,
                                endpoint_a=endpoint_a,
                                endpoint_b=endpoint_b,
                                top_k=3,
                                max_hops=2,
                            )
                            if ppr_paths:
                                p2p_paths_added = len(ppr_paths)
                                ppr_cids = [
                                    cid for p in ppr_paths for h in p for cid in h.get("source_chunk_ids", [])
                                    if cid not in pass1_ids
                                ]
                                if ppr_cids:
                                    extra_sup = self.rank_supporting_chunks(
                                        assessment.gap_query, ppr_cids, top_k=graph_top_k
                                    )
                                    p2_graph_chunks_added = len(extra_sup)
                                    res.supporting_chunks = self._merge_vector_chunks(
                                        res.supporting_chunks, extra_sup, max_chunks=graph_top_k
                                    )
                    p2p_ms = (time.perf_counter() - t_p2p) * 1000
                eg_trace.update({
                    "triggered": True,
                    "gap_query": assessment.gap_query,
                    "pass2_vector_ms": round(p2v_ms, 3),
                    "pass2_vector_new_chunks": len(pass2_vec),
                    "pass2_ppr_ms": round(p2p_ms, 3),
                    "pass2_ppr_paths_added": p2p_paths_added,
                    "pass2_graph_chunks_added": p2_graph_chunks_added,
                })
            eg_trace["latency_ms"] = round((time.perf_counter() - t_eg0) * 1000, 3)

        if self.coverage_selector is not None:
            unified_trace = self._coverage_select_merge(question, res, vec_query)
        elif self.pool_rerank:
            unified_trace = self._pool_rerank_merge(question, res, vec_query, d.metadata_filters or None)
        else:
            unified_trace = self._unified_rerank_merge(question, res) if self.unified_rerank else None
        bridge_trace = self._bridge_resolve_merge(question, res) if self.bridge_resolver is not None else None
        vec_ids = {c.chunk_id for c in res.vector_chunks}
        graph_ids = {c.chunk_id for c in res.supporting_chunks}
        res.pipeline_trace = {
            "flow_pattern": self._flow_pattern(d, res),
            "entity_resolution": er_trace,
            "routing": routing_trace,
            "vector_pass1": vector_pass1_trace,
            "vector_seeded_entry": vs_trace,
            "cypher_template": cypher_trace,
            "endpoint_bridging": eb_trace,
            "hipporag_ppr": ppr_trace,
            "floor_short_circuit": {"triggered": floor_triggered, "reason": floor_reason},
            "path_selection": path_sel_trace,
            "graph_chunk_fetch": gcf_trace,
            "evidence_gap": eg_trace,
            "context_merge": {
                "vector_in": len(res.vector_chunks),
                "graph_in": len(res.supporting_chunks),
                "duplicates_merged": len(vec_ids & graph_ids),
                "final_count": len(vec_ids | graph_ids),
            },
        }
        if unified_trace is not None:
            res.pipeline_trace["unified_rerank"] = unified_trace
        if bridge_trace is not None:
            res.pipeline_trace["bridge_resolver"] = bridge_trace
        return res

    def _bridge_resolve_merge(self, question: str, res: RetrievalResult) -> Dict[str, Any]:
        """Second retrieval pass driven by the bridge resolver; see `bridge_resolver` in __init__."""
        from collections import Counter

        br = self.bridge_resolver
        t0 = time.perf_counter()
        in_g = {c.chunk_id for c in res.supporting_chunks}
        pool: Dict[str, RetrievedChunk] = {}
        for c in list(res.vector_chunks) + list(res.supporting_chunks):
            pool.setdefault(c.chunk_id, c)
        ranked = sorted(pool.values(), key=lambda c: -c.score)[: self.final_k]
        counts: Counter = Counter()
        for c in ranked:
            for eid in c.entity_ids:
                if not str(eid).startswith("paper::") and self.router.graph.has_entity(eid):
                    counts[eid] += 1
        hints = [self._entity_meta(e)["canonical_name"] for e, _ in counts.most_common(15)]
        queries, trace = br.resolve(question, [c.context_prefixed_text for c in ranked], hints)
        out: Dict[str, Any] = {"ran": bool(queries), "queries": queries, "complete": trace["complete"],
                               "missing": trace["missing"], "fallback": trace["fallback"], "added": [], "entity_hints": len(hints)}
        if not queries:
            out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            return out
        keep = ranked[: max(1, self.final_k - self.bridge_slots)]
        keep_ids = {c.chunk_id for c in keep}
        reranker = getattr(self.router.vectors, "default_reranker", None)
        if self.bridge_rerank and reranker is not None:
            # No reserved slots: the second-pass hits compete with the current passages in one rerank whose query
            # names the missing fact, so a hit enters only if it beats an existing passage on that fact.
            cur_ids = {c.chunk_id for c in ranked}
            cand = list(ranked)
            for q in queries:
                for c in self.router.vectors.search_hybrid_rrf(q, top_k=10):
                    if c.chunk_id not in cur_ids:
                        cur_ids.add(c.chunk_id)
                        cand.append(replace(c, mode="bridge_pass2"))
            rq = f"{question}\nStill needed: {trace['missing'] or '; '.join(queries)} (search: {'; '.join(queries)})"
            scores = reranker.score(rq, [c.context_prefixed_text for c in cand])
            top = sorted(zip(cand, scores), key=lambda t: -t[1])[: self.final_k]
            new = [replace(c, score=float(s), rank=r) for r, (c, s) in enumerate(top, 1)]
            res.supporting_chunks = [c for c in new if c.chunk_id in in_g]
            res.vector_chunks = [c for c in new if c.chunk_id not in in_g]
            out["added"] = [c.chunk_id for c in new if c.mode == "bridge_pass2"]
            out["mode"] = "rerank"
            out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            return out
        lists = [[c for c in self.router.vectors.search_hybrid_rrf(q, top_k=8) if c.chunk_id not in keep_ids] for q in queries]
        extra: List[RetrievedChunk] = []
        seen: set = set()
        for rank in range(8):
            for lst in lists:
                if rank < len(lst) and lst[rank].chunk_id not in seen and len(extra) < self.bridge_slots:
                    extra.append(replace(lst[rank], score=0.5, rank=len(keep) + len(extra) + 1, mode="bridge_pass2"))
                    seen.add(lst[rank].chunk_id)
        res.supporting_chunks = [c for c in keep if c.chunk_id in in_g]
        res.vector_chunks = [c for c in keep if c.chunk_id not in in_g] + extra
        out["added"] = [c.chunk_id for c in extra]
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        return out

    def _path_chunks(self, res: RetrievalResult, limit: int = 12) -> List[RetrievedChunk]:
        """Chunks cited by the top-3 selected paths, in hop order, deduplicated (empty unless `path_pool`)."""
        tr = res.template_result
        if not self.path_pool or tr is None or not tr.paths:
            return []
        ids: List[str] = []
        for path in tr.paths[:3]:
            for h in path:
                for cid in h.get("source_chunk_ids") or []:
                    if cid not in ids:
                        ids.append(cid)
        ids = ids[:limit]
        by_id = {c.chunk_id: c for c in self.router.vectors.fetch_chunks_by_ids(ids)}
        return [by_id[i] for i in ids if i in by_id]

    def _coverage_select_merge(self, question: str, res: RetrievalResult, vec_query: str) -> Optional[Dict[str, Any]]:
        """Choose the final passages with one coverage-aware LLM call over vector + graph candidates.

        Pool (prior order): the reranked vector chunks, the graph-lane chunks, then the remaining first-stage
        hybrid candidates. The selected graph paths are given to the selector as hints about which parts the
        question has. Selected chunks are returned to the lane they came from, scored by selection order so the
        prompt lists the most important passage first.
        """
        sel = self.coverage_selector
        t0 = time.perf_counter()
        in_v = {c.chunk_id for c in res.vector_chunks}
        in_g = {c.chunk_id for c in res.supporting_chunks}
        pool: Dict[str, RetrievedChunk] = {}
        for c in list(res.vector_chunks) + list(res.supporting_chunks):
            pool.setdefault(c.chunk_id, c)
        depth = int(self.vector_candidate_k or 20)
        for c in self.router.vectors.search_hybrid_rrf(vec_query, top_k=depth):
            if c.chunk_id not in pool:
                pool[c.chunk_id] = c
                in_v.add(c.chunk_id)
        for c in self._path_chunks(res):
            if c.chunk_id not in pool:
                pool[c.chunk_id] = c
            in_g.add(c.chunk_id)
        ids = list(pool)[: sel.max_candidates]
        hints: List[str] = []
        tr = res.template_result
        if tr is not None and tr.paths:
            for path in tr.paths[:3]:
                for h in path:
                    txt = verbalize_hop(h)
                    if txt and txt not in hints:
                        hints.append(txt)
        picked, trace = sel.select(question, [pool[i].context_prefixed_text for i in ids], k=self.final_k, hints=hints)
        chosen = [ids[i] for i in picked]
        n = max(len(chosen), 1)
        res.vector_chunks = [replace(pool[i], score=round(1.0 - 0.05 * r / n, 4), rank=r + 1)
                             for r, i in enumerate(chosen) if i in in_v]
        res.supporting_chunks = [replace(pool[i], score=round(1.0 - 0.05 * r / n, 4), rank=r + 1)
                                 for r, i in enumerate(chosen) if i in in_g]
        kept = set(chosen)
        return {
            "mode": "coverage_selector", "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            "pool": len(ids), "kept": len(kept), "graph_kept": len(kept & in_g), "vector_kept": len(kept & in_v),
            "hints": len(hints), "needs": trace.get("needs", []), "fallback": trace.get("fallback", False),
        }

    def _pool_rerank_merge(self, question: str, res: RetrievalResult, vec_query: str,
                           filters: Any = None) -> Optional[Dict[str, Any]]:
        """Rerank the full candidate pool (vector top `pool_vector_k` + graph lane + mention expansion) once.

        The vector and graph lanes keep only their top few chunks; this pool brings back everything they found
        so the final reranker, not the per-lane filters, decides. Expansion candidates carry a
        "[Graph link: ...]" note naming the entity that connects them to a retrieved passage, so a
        hidden-hop paragraph that shares no words with the question can still be judged on its role.
        """
        reranker = getattr(self.router.vectors, "default_reranker", None)
        if reranker is None:
            return None
        t0 = time.perf_counter()
        in_v = {c.chunk_id for c in res.vector_chunks}
        in_g = {c.chunk_id for c in res.supporting_chunks}
        pool: Dict[str, RetrievedChunk] = {}
        for c in list(res.vector_chunks) + list(res.supporting_chunks):
            pool.setdefault(c.chunk_id, c)
        for c in self.router.vectors.search_hybrid_rrf(vec_query, top_k=self.pool_vector_k, filters=filters):
            if c.chunk_id not in pool:
                pool[c.chunk_id] = c
                in_v.add(c.chunk_id)
        for c in self._path_chunks(res):
            if c.chunk_id not in pool:
                pool[c.chunk_id] = c
            in_g.add(c.chunk_id)
        notes: Dict[str, str] = {}
        expanded: List[str] = []
        if self.mention_expander is not None:
            seeds = list(dict.fromkeys([c.chunk_id for c in res.vector_chunks] + [c.chunk_id for c in res.supporting_chunks]))
            seeds = seeds[: self.expansion_seeds]
            cands = self.mention_expander.expand(seeds, question=question, exclude=set(pool), limit=self.expansion_k)
            fetched = {c.chunk_id: c for c in self.router.vectors.fetch_chunks_by_ids([x.chunk_id for x in cands])}
            for x in cands:
                ch = fetched.get(x.chunk_id)
                if ch is None:
                    continue
                if filters and not SearchFilters.coerce(filters).matches(ch):
                    continue
                seed = pool.get(x.seed)
                seed_title = (seed.paper_title or seed.paper_id) if seed is not None else x.seed.split("::", 1)[0]
                pool[x.chunk_id] = replace(ch, mode="mention_expansion")
                in_g.add(x.chunk_id)
                expanded.append(x.chunk_id)
                notes[x.chunk_id] = (f"[Graph link: mentions {', '.join(x.via)}, also mentioned in the retrieved "
                                     f"passage from \"{seed_title}\"]")
        ids = list(pool)
        cap = getattr(reranker, "max_candidates", None)
        if cap is not None and len(ids) > int(cap):
            # keep the expansion candidates: they are the only route to a hidden hop; trim the vector tail instead
            keep_exp = [i for i in ids if i in notes]
            rest = [i for i in ids if i not in notes][: max(int(cap) - len(keep_exp), self.final_k)]
            ids = rest + keep_exp
        texts = [f"{notes[i]}\n{pool[i].context_prefixed_text}" if i in notes else pool[i].context_prefixed_text for i in ids]
        scores = reranker.score(question, texts)
        top = sorted(zip(ids, scores), key=lambda t: -t[1])[: self.final_k]
        res.vector_chunks = [replace(pool[i], score=float(s), rank=r) for r, (i, s) in enumerate(top, 1) if i in in_v]
        res.supporting_chunks = [replace(pool[i], score=float(s), rank=r) for r, (i, s) in enumerate(top, 1) if i in in_g]
        kept = {i for i, _ in top}
        return {
            "mode": "pool_rerank",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            "pool": len(ids),
            "kept": len(kept),
            "graph_kept": len(kept & in_g),
            "vector_kept": len(kept & in_v),
            "expansion_candidates": expanded,
            "expansion_kept": sorted(kept & set(expanded)),
        }

    def _unified_rerank_merge(self, question: str, res: RetrievalResult) -> Optional[Dict[str, Any]]:
        """Score graph and vector candidates together (one reranker call), keep the best `final_k`.

        Both lanes then carry scores on the same [0, 1] scale, so the merge in `assemble_context` ranks them
        by relevance instead of by which lane produced them.
        """
        reranker = getattr(self.router.vectors, "default_reranker", None)
        if reranker is None or not res.supporting_chunks:
            return None
        t0 = time.perf_counter()
        in_v = {c.chunk_id for c in res.vector_chunks}
        in_g = {c.chunk_id for c in res.supporting_chunks}
        pool: Dict[str, RetrievedChunk] = {}
        for c in list(res.vector_chunks) + list(res.supporting_chunks):
            pool.setdefault(c.chunk_id, c)
        for c in self._path_chunks(res):
            if c.chunk_id not in pool:
                pool[c.chunk_id] = c
            in_g.add(c.chunk_id)
        ids = list(pool)
        cap = getattr(reranker, "max_candidates", None)
        if cap is not None and len(ids) > int(cap):
            ids = ids[: int(cap)]
        scores = reranker.score(question, [pool[i].context_prefixed_text for i in ids])
        top = sorted(zip(ids, scores), key=lambda t: -t[1])[: self.final_k]
        res.vector_chunks = [replace(pool[i], score=float(s), rank=r) for r, (i, s) in enumerate(top, 1) if i in in_v]
        res.supporting_chunks = [replace(pool[i], score=float(s), rank=r) for r, (i, s) in enumerate(top, 1) if i in in_g]
        kept = {i for i, _ in top}
        return {
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            "pool": len(ids),
            "kept": len(kept),
            "graph_kept": len(kept & in_g),
            "vector_kept": len(kept & in_v),
            "both_kept": len(kept & in_g & in_v),
        }

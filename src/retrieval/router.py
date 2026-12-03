"""QueryRouter: entity linking, the router LLM call, the subject gate and Cypher-template selection, producing a RoutingDecision."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
import logging
import re
import time

from src.config import settings
from src.retrieval.cypher_templates import CypherTemplateId, validate_params
from src.retrieval.router_llm import HeuristicRouterLLM, RouterLLM, _CONNECT_RE, _LINEAGE_RE, _invoke_classify
from src.retrieval.routing_models import QueryIntent, RouteType, RoutingDecision, _PREFIX_TYPES
from src.retrieval.subject_gate import unverified_mentioned_models, unverified_subjects


logger = logging.getLogger(__name__)


CONFIDENCE_FLOOR = 0.78


# ---------------------------------------------------------------------------
# Router (slot filling + fallbacks + telemetry)
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"\b(?:since|after|from|in or after)\s+(20\d\d)\b", re.I)


_CATEGORY_WORDS = {"attention": "attention", "positional": "positional", "position": "positional", "norm": "norm",
                   "activation": "activation", "moe": "moe_routing", "routing": "moe_routing", "kv cache": "kv_cache"}


_AGG_REL_WORDS = (("mitigat", "MITIGATES"), ("reduc", "MITIGATES"), ("reliev", "MITIGATES"),
                  ("build on", "EXTENDS"), ("modify", "EXTENDS"), ("extend", "EXTENDS"), ("introduc", "INTRODUCES"),
                  ("beat", "OUTPERFORMS_ON"), ("outperform", "OUTPERFORMS_ON"),
                  ("evaluat", "EVALUATED_ON"), ("report results", "EVALUATED_ON"),
                  ("adopt", "ADOPTS_COMPONENT"), ("show up in", "ADOPTS_COMPONENT"), ("used by", "ADOPTS_COMPONENT"))


_MULTI_SOURCE_RE = re.compile(r"\b(more than one|multiple|several|shared by|in common)\b", re.I)


# Structural multi-hop signals (fix #1). A question matching these must not be locked into VECTOR_ONLY
# by detail phrases such as "how much" / "how many".
_BRIDGE_RE = re.compile(
    r"\b(predecessor|successor|earlier|first (validated|introduced|appeared)|validated in|introduced (by|in|with)|"
    r"inherited|descend\w*|built (on|around)|started from|initiali[sz]ed from|distilled|precursor|"
    r"(the|that|its|whose) (mechanism|algorithm|method|component|model|technique|checkpoint|paper|study|scheme|optimization|"
    r"design|recipe|attention|series|system|engine|objective) (that|which|whose|used|adopted|introduced|described|it|of|in)|"
    r"without (a|the) (critic|reward model|value model)|described as)\b", re.I)


_WH_RE = re.compile(r"\b(what|which|how|why|when|where|whose)\b", re.I)


_YESNO_CLAUSE_RE = re.compile(r",?\s+(and|or)\s+(does|did|is|are|can|do|was|were)\b", re.I)


_ATTENTION_CTX_RE = re.compile(r"\b(attention|mechanism|heads?)\b", re.I)


_LINEAGE_ROOT_PREFIXES = ("arch_component::", "inference_technique::", "training_method::")


class QueryRouter:
    def __init__(
        self,
        resolver: Any,
        graph_store: Any,
        vector_store: Any,
        llm: Optional[RouterLLM] = None,
        telemetry_path: Optional[Path] = None,
        confidence_floor: float = CONFIDENCE_FLOOR,
        semantic_embed_fn: Optional[Callable[[List[str]], List[Any]]] = None,
        min_semantic_sim: float = 0.78,
    ) -> None:
        self.resolver = resolver
        self.graph = graph_store
        self.vectors = vector_store
        self.llm = llm or HeuristicRouterLLM(entity_detector=self._entity_names)
        fallback = getattr(self.llm, "fallback", None)
        if isinstance(fallback, HeuristicRouterLLM):  # e.g. GeminiRouterLLM's offline fallback
            fallback.entity_detector = self._entity_names
        self.telemetry_path = Path(telemetry_path) if telemetry_path else settings.cache_dir / "routing_decisions.jsonl"
        self.confidence_floor = confidence_floor
        self.min_semantic_sim = min_semantic_sim
        if semantic_embed_fn is None:
            # Tier 3 needs a real semantic embedder; the offline mock embedder opts out (it would rate any two
            # normalization phrases as near-identical).
            embedder = getattr(vector_store, "embedder", None)
            if embedder is not None and getattr(embedder, "supports_semantic_linking", True):
                semantic_embed_fn = lambda texts: embedder.embed_documents(list(texts))  # noqa: E731
        self.semantic_embed_fn = semantic_embed_fn
        self._in_graph: Dict[str, bool] = {}

    def _has_entity(self, eid: str) -> bool:
        if eid not in self._in_graph:
            self._in_graph[eid] = bool(self.graph.has_entity(eid))
        return self._in_graph[eid]

    def _entity_type(self, eid: str) -> str:
        node = getattr(self.resolver, "nodes", {}).get(eid)
        if node is not None:
            return node.entity_type.value
        props = getattr(self.graph, "nodes", {}).get(eid, {})
        if props.get("entity_type"):
            return str(props["entity_type"])
        prefix = str(eid).split("::", 1)[0]
        return _PREFIX_TYPES.get(prefix, prefix)

    def _entity_meta(self, eid: str) -> Dict[str, str]:
        node = getattr(self.resolver, "nodes", {}).get(eid)
        if node is not None:
            return {"entity_id": eid, "canonical_name": node.canonical_name, "entity_type": node.entity_type.value}
        props = getattr(self.graph, "nodes", {}).get(eid, {})
        cname = props.get("canonical_name") or props.get("title") or eid
        return {"entity_id": eid, "canonical_name": cname, "entity_type": self._entity_type(eid)}

    def _matched_surface(self, eid: str, text: str) -> str:
        node = getattr(self.resolver, "nodes", {}).get(eid)
        if node is None:
            return eid
        low = text.lower()
        surfaces = sorted([node.canonical_name] + list(node.aliases), key=len, reverse=True)
        for s in surfaces:
            if s and s.lower() in low:
                return s
        return node.canonical_name

    def _introduced_by(self, paper_id: str) -> List[str]:
        """Concepts a paper INTRODUCES, read from the graph (works for Neo4j and the in-memory store)."""
        return [n["target"] for n in self.graph.neighbors(paper_id)
                if n["relation_type"] == "INTRODUCES" and n["source"] == paper_id
                and n["target"].startswith(("model_family::", "arch_component::"))]

    def link_entities(
        self,
        question: str,
        ids: List[str],
        extracted: Sequence[str],
        extracted_only: bool = False,
    ) -> List[Any]:
        """Query-time entity linking for everything the Tier-1 alias scan missed (appends to `ids` in place).

        1. Router-extracted names with no alias-scan hit -> resolver.link_query_entity (Tier 1/2/3).
        2. Paper titles in the question -> the Paper node (gated: INTRODUCES concepts are expanded ONLY
           when < 1 concrete non-paper entity was resolved from the question).
        3. Question noun phrases containing no alias-scan mention -> Tier 1/2/3.
        All surviving Tier-3 phrase candidates are embedded in a single batch call.
        """
        r = self.resolver
        if not hasattr(r, "link_query_entity_detailed"):
            return []
        no_introduces = lambda _pid: []  # defer paper->INTRODUCES expansion until concrete entities are checked
        kw_no_embed = dict(min_semantic_sim=self.min_semantic_sim, embed_fn=None,
                           candidate_filter=self._has_entity, introduces_fn=no_introduces)
        links: List[Any] = []
        matched_papers: List[Any] = []
        tier3_candidates: List[str] = []

        def add(found: List[Any]) -> bool:
            added = False
            for link in found:
                if link.entity_id not in ids:
                    ids.append(link.entity_id)
                    links.append(link)
                    added = True
                    if str(link.entity_id).startswith("paper::") and "PAPER_INTRODUCES" not in str(link.tier):
                        matched_papers.append(link)
            return added

        for name in extracted:
            if not self._resolve_ids(name):
                found = r.link_query_entity_detailed(name, **kw_no_embed)
                if found:
                    add(found)
                else:
                    tier3_candidates.append(name)

        if not extracted_only:
            for pid in r.find_paper_mentions(question):
                if self._has_entity(pid) and pid not in ids:
                    add(r._paper_links(pid, r.nodes[pid].canonical_name, "TIER_1_PAPER_TITLE", 1.0,
                                       r.nodes[pid].canonical_name, no_introduces, self._has_entity))
            paper_words = {t for pid in ids if pid.startswith("paper::") and pid in r.nodes
                           for t in r.nodes[pid].canonical_name.lower().split()}
            from src.ingestion.entity_resolver import _QUERY_GENERIC_TOKENS, _content_tokens, extract_query_phrases

            for phrase in extract_query_phrases(question):
                if r.resolve_text_mentions_in_chunk(phrase) or set(phrase.lower().split()) <= paper_words:
                    continue
                found = r.link_query_entity_detailed(phrase, **kw_no_embed)
                if found:
                    add(found)
                else:
                    tier3_candidates.append(phrase)
        else:
            from src.ingestion.entity_resolver import _QUERY_GENERIC_TOKENS, _content_tokens

        can_tier3 = bool(self.semantic_embed_fn) and bool(
            getattr(r, "query_node_embeddings", None) or getattr(r, "allow_live_node_embed", True)
        )
        if can_tier3 and tier3_candidates:
            unique_phrases: List[str] = []
            for p in tier3_candidates:
                cleaned = re.sub(r"\s+", " ", p or "").strip(" ?.,;:!\"'")
                core = [t for t in _content_tokens(cleaned) if t not in _QUERY_GENERIC_TOKENS]
                if len(core) >= 2 and cleaned not in unique_phrases:
                    unique_phrases.append(cleaned)
            if unique_phrases:
                phrase_vecs: Dict[str, Any] = {}
                try:
                    phrase_vecs = dict(zip(unique_phrases, self.semantic_embed_fn(unique_phrases)))
                except Exception as exc:  # an embedding outage must not break routing
                    logger.warning("Batched phrase embedding failed: %s", exc)
                if phrase_vecs:
                    def batched_embed(texts: Sequence[str]) -> List[Any]:
                        if len(texts) == 1 and texts[0] in phrase_vecs:
                            return [phrase_vecs[texts[0]]]
                        return self.semantic_embed_fn(list(texts))

                    kw_embed = {**kw_no_embed, "embed_fn": batched_embed}
                    for phrase in unique_phrases:
                        try:
                            add(r.link_query_entity_detailed(phrase, **kw_embed))
                        except Exception as exc:
                            logger.warning("Entity linking failed for %r: %s", phrase, exc)

        # Gate T1·paper INTRODUCES expansion: only expand when < 1 concrete non-paper entity resolved.
        concrete_non_paper = [e for e in ids if not str(e).startswith("paper::")]
        if len(concrete_non_paper) < 1 and matched_papers:
            from src.ingestion.entity_resolver import QueryEntityLink

            for plink in matched_papers:
                pid = plink.entity_id
                for eid in self._introduced_by(pid):
                    if eid != pid and self._has_entity(eid) and eid not in ids:
                        name = self._entity_meta(eid)["canonical_name"]
                        exp_link = QueryEntityLink(
                            plink.phrase, eid, name, f"{plink.tier}_PAPER_INTRODUCES",
                            round(float(plink.score), 4), plink.matched_surface,
                        )
                        ids.append(eid)
                        links.append(exp_link)
        return links

    def _resolve_ids(self, text: str) -> List[str]:
        """Graph entity ids mentioned in text, ordered by first appearance."""
        low = text.lower()
        ids = [e for e in self.resolver.resolve_text_mentions_in_chunk(text) if self.graph.has_entity(e)]

        def first_pos(eid: str) -> int:
            node = self.resolver.nodes[eid]
            pos = [low.find(s.lower()) for s in [node.canonical_name] + list(node.aliases)]
            return min([p for p in pos if p >= 0], default=len(low))

        return sorted(ids, key=lambda e: (first_pos(e), e))

    def _entity_names(self, text: str) -> List[str]:
        return [self.resolver.nodes[e].canonical_name for e in self._resolve_ids(text)]

    def _validate_llm_template(self, tid: CypherTemplateId, raw_params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Validate LLM-assigned template + slots via validate_params() and graph entity checks."""
        try:
            validated = validate_params(tid, raw_params or {})
        except Exception:
            return None
        for key in (
            "root_entity_id", "model_a_id", "model_b_id",
            "bottleneck_id", "entity_a_id", "entity_b_id", "anchor_entity_id",
        ):
            val = validated.get(key)
            if val is not None and not self._has_entity(val):
                return None
        if tid == CypherTemplateId.T6_DYNAMIC_SUBGRAPH_FALLBACK:
            seeds = validated.get("seed_entity_ids") or []
            if not seeds or not all(self._has_entity(s) for s in seeds):
                return None
        raw_keys = set(raw_params or {})
        clean = {k: v for k, v in validated.items() if k in raw_keys}
        if tid == CypherTemplateId.T5_CORPUS_AGGREGATION:
            clean["relation_type"] = validated["relation_type"]
            if "category" in validated and ("category" in raw_keys or validated["category"] is not None):
                clean["category"] = validated["category"]
            if "min_year" in validated and ("min_year" in raw_keys or validated["min_year"] is not None):
                clean["min_year"] = validated["min_year"]
            if validated.get("anchor_entity_id") is not None:
                clean["anchor_entity_id"] = validated["anchor_entity_id"]
            if "min_sources" in raw_keys or validated.get("min_sources", 1) > 1:
                clean["min_sources"] = validated["min_sources"]
        return clean

    def _select_template(self, intent: QueryIntent, graph_text: str, ids: List[str]) -> tuple:
        def first(prefix: str) -> Optional[str]:
            return next((e for e in ids if e.startswith(prefix)), None)

        if intent == QueryIntent.CORPUS_AGGREGATION:
            low = graph_text.lower()
            rel = next((r for w, r in _AGG_REL_WORDS if w in low), None)
            if rel is None:
                return None, {}  # no relation to aggregate over -> T6 (seeded broadly, see route())
            anchors = [e for e in ids if not e.startswith("paper::")]
            anchor = anchors[0] if len(anchors) == 1 else None
            cat = None if anchor else next((c for w, c in _CATEGORY_WORDS.items() if re.search(rf"\b{w}\b", low)), None)
            year = _YEAR_RE.search(graph_text)
            params: Dict[str, Any] = {"relation_type": rel, "category": cat, "min_year": int(year.group(1)) if year else None}
            if anchor:
                params["anchor_entity_id"] = anchor
            if _MULTI_SOURCE_RE.search(graph_text):
                params["min_sources"] = 2
            return CypherTemplateId.T5_CORPUS_AGGREGATION, params
        if not ids:
            return None, {}
        if intent == QueryIntent.LINEAGE_MULTI_HOP:
            if _CONNECT_RE.search(graph_text) and not _LINEAGE_RE.search(graph_text) and len(ids) >= 2:
                return CypherTemplateId.T4_BRIDGE_PATH_2_TO_3_HOP, {"entity_a_id": ids[0], "entity_b_id": ids[-1]}
            root = next((e for e in ids if e.startswith(_LINEAGE_ROOT_PREFIXES)), ids[0])
            return CypherTemplateId.T1_COMPONENT_LINEAGE, {"root_entity_id": root}
        if intent == QueryIntent.MODEL_OR_COMPONENT_COMPARISON:
            models = [e for e in ids if e.startswith("model_family::")] or ids
            return CypherTemplateId.T2_MODEL_ARCHITECTURE_DIFF, {"model_a_id": models[0],
                                                                 "model_b_id": models[1] if len(models) > 1 else None}
        if intent == QueryIntent.BOTTLENECK_TRACE:
            return CypherTemplateId.T3_BOTTLENECK_SOLVERS, {"bottleneck_id": first("bottleneck::") or ids[0]}
        return None, {}

    def _directly_linked(self, a: str, b: str) -> bool:
        return any(n["neighbor"] == b for n in self.graph.neighbors(a))

    def structural_signals(self, question: str, ids: List[str]) -> List[str]:
        """Signals that a question needs graph structure even though it reads like a single lookup (fix #1)."""
        signals: List[str] = []
        m = _BRIDGE_RE.search(question)
        if m:
            signals.append(f"implicit bridge phrase '{m.group(0)}'")
        if len(_WH_RE.findall(question)) + len(_YESNO_CLAUSE_RE.findall(question)) >= 2:
            signals.append("multi-clause question")
        concrete = [e for e in ids if not e.startswith("paper::")]
        if len(concrete) >= 2:
            # Union-find over direct edges between the named entities: if they do not form one connected
            # group, answering needs a bridge (multi-hop) or the pairing is a false premise (caveat).
            parent = {e: e for e in concrete}

            def find(x: str) -> str:
                while parent[x] != x:
                    x = parent[x]
                return x

            for i, a in enumerate(concrete):
                for b in concrete[i + 1:]:
                    if self._directly_linked(a, b):
                        parent[find(a)] = find(b)
            groups = {find(e) for e in concrete}
            if len(groups) > 1:
                models = [e for e in concrete if e.startswith("model_family::")]
                others = [e for e in concrete if not e.startswith("model_family::")]
                kind = "possible false premise" if models and others else "multi-entity bridge"
                signals.append(f"{kind}: {len(groups)} disconnected entity groups among {concrete}")
        return signals

    def _apply_transformer_attention_hint(self, question: str, ids: List[str], link_meta: Dict[str, Dict[str, Any]]) -> None:
        # "the original Transformer's mechanism" in an attention context means Multi-Head Attention.
        mha = "arch_component::multi_head_attention"
        anchor = next((t for t in ("model_family::transformer", "arch_component::transformer") if t in ids), None)
        if anchor and mha not in ids and _ATTENTION_CTX_RE.search(question) and self._has_entity(mha):
            ids.insert(ids.index(anchor) + 1, mha)
            link_meta[mha] = {"tier": "TIER_1_ALIAS", "phrase": "attention mechanism", "score": 1.0}

    def route(self, question: str) -> RoutingDecision:
        t0 = time.perf_counter()

        # Stage 1: Entity Resolution BEFORE Agent Router
        t_er0 = time.perf_counter()
        ids = self._resolve_ids(question)
        link_meta: Dict[str, Dict[str, Any]] = {
            eid: {"tier": "TIER_1_ALIAS", "phrase": self._matched_surface(eid, question), "score": 1.0}
            for eid in ids
        }
        links = self.link_entities(question, ids, ())
        for l in links:
            link_meta.setdefault(l.entity_id, {"tier": l.tier, "phrase": l.phrase, "score": float(l.score)})
        self._apply_transformer_attention_hint(question, ids, link_meta)
        er_ms = (time.perf_counter() - t_er0) * 1000

        candidate_entities = [self._entity_meta(eid) for eid in ids]

        # Stage 2: Agent Router LLM receives resolved graph entities
        t_route0 = time.perf_counter()
        out = _invoke_classify(self.llm.classify, question, candidate_entities)
        graph_text = out.graph_subquery or out.standalone_query

        # Check any extra extracted_entities missed initially
        t_er1 = time.perf_counter()
        unresolved_extra: List[str] = []
        for name in out.extracted_entities:
            hits = self._resolve_ids(name)
            if hits:
                for eid in hits:
                    if eid not in ids:
                        ids.append(eid)
                        link_meta[eid] = {"tier": "TIER_1_ALIAS", "phrase": name, "score": 1.0}
            else:
                unresolved_extra.append(name)
        if unresolved_extra:
            extra_links = self.link_entities(question, ids, unresolved_extra, extracted_only=True)
            links.extend(extra_links)
            for l in extra_links:
                link_meta.setdefault(l.entity_id, {"tier": l.tier, "phrase": l.phrase, "score": float(l.score)})
        self._apply_transformer_attention_hint(question, ids, link_meta)
        er_extra_ms = (time.perf_counter() - t_er1) * 1000
        er_ms += er_extra_ms

        entity_links = [{**vars(l), "entity_type": self._entity_type(l.entity_id)} for l in links]
        resolved_entities = [
            {**self._entity_meta(eid), **link_meta.get(eid, {"tier": "TIER_1_ALIAS", "phrase": eid, "score": 1.0})}
            for eid in ids
        ]

        router_model = getattr(self.llm, "last_model_used", None) or getattr(self.llm, "name", "custom")
        d = RoutingDecision(
            question=question, standalone_query=out.standalone_query, graph_subquery=out.graph_subquery,
            vector_subquery=out.vector_subquery, route=out.route, original_route=out.route, query_intent=out.query_intent,
            confidence=out.confidence, extracted_entities=out.extracted_entities,
            mentioned_models=list(out.mentioned_models), resolved_entity_ids=ids,
            resolved_entities=resolved_entities, entity_links=entity_links,
            metadata_filters=out.metadata_filters, router_model=router_model,
        )

        refused_at: Optional[str] = None
        if "mentioned_models" in out.model_fields_set:
            missing = unverified_mentioned_models(
                question,
                out.mentioned_models,
                self.vectors,
                resolver=self.resolver,
                graph_store=self.graph,
            )
            d.subject_gate_source = "llm_mentioned_models"
        else:
            missing = unverified_subjects(question, self.vectors)  # offline / legacy stub fallback
            d.subject_gate_source = "regex_fallback"
        d.subject_gate_checked = True

        if d.route == RouteType.OUT_OF_SCOPE:
            refused_at = "router_llm"
            if missing:
                d.unverified_subjects = missing
        elif missing:
            d.route, d.query_intent, d.unverified_subjects = RouteType.OUT_OF_SCOPE, QueryIntent.UNSUPPORTED_DOMAIN, missing
            refused_at = "subject_gate"
            d.fallback_reasons.append(f"subject not in indexed corpus: {', '.join(missing)}")

        borrowed_entities: List[Dict[str, str]] = []
        vs_reason = ""
        if d.route != RouteType.OUT_OF_SCOPE:
            if d.confidence < self.confidence_floor and d.route != RouteType.HYBRID_PARALLEL:
                d.route, d.fallback_triggered = RouteType.HYBRID_PARALLEL, True
                d.fallback_reasons.append(f"confidence {d.confidence:.2f} < {self.confidence_floor}")
            if d.route == RouteType.VECTOR_ONLY:  # fix #1: structural signals override detail phrases
                signals = self.structural_signals(question, ids)
                if signals:
                    d.route, d.structural_upgrade, d.structural_signals = RouteType.HYBRID_PARALLEL, True, signals
                    d.fallback_reasons.append("structural upgrade VECTOR_ONLY -> HYBRID_PARALLEL: " + "; ".join(signals))
            if d.route in (RouteType.GRAPH_ONLY, RouteType.HYBRID_PARALLEL):
                d.graph_subquery = d.graph_subquery or question
                d.vector_subquery = d.vector_subquery or question

                assigned_tid: Optional[CypherTemplateId] = None
                assigned_params: Dict[str, Any] = {}
                if out.cypher_template_id is not None:
                    validated = self._validate_llm_template(out.cypher_template_id, out.template_params)
                    if validated is not None:
                        assigned_tid, assigned_params = out.cypher_template_id, validated
                        d.template_assigned_by = "llm"
                    else:
                        d.fallback_reasons.append(
                            f"LLM template {out.cypher_template_id.value} invalid -> heuristic fallback"
                        )

                if assigned_tid is None:
                    tid, params = self._select_template(d.query_intent, graph_text, ids)
                    if tid is None:
                        seeds = [e for e in ids if not e.startswith("paper::")]
                        aggregate = d.query_intent == QueryIntent.CORPUS_AGGREGATION
                        if not seeds or aggregate:
                            # Aggregation questions seed from a wider vector slice so the subgraph spans the corpus.
                            # A question naming only a paper (no concept) is vector-seeded too.
                            hits = self.vectors.search_hybrid_reranked(d.graph_subquery, top_k=5 if aggregate else 2,
                                                                       filters=d.metadata_filters or None)
                            extra = list(dict.fromkeys(e for h in hits for e in h.entity_ids if self._has_entity(e)))
                            borrowed_entities = [self._entity_meta(e) for e in extra if e not in seeds]
                            seeds = list(dict.fromkeys(seeds + extra))
                            d.vector_seeded = True
                            vs_reason = ("aggregation" if aggregate else "0 entities resolved") + " -> vector-seeded graph entry"
                            d.fallback_reasons.append(vs_reason)
                        seeds = seeds or list(ids)
                        d.fallback_reasons.append("no T1-T5 fit -> T6 dynamic subgraph")
                        tid, params = CypherTemplateId.T6_DYNAMIC_SUBGRAPH_FALLBACK, {"seed_entity_ids": seeds}
                    assigned_tid, assigned_params = tid, params
                    d.template_assigned_by = "heuristic_fallback"
                d.cypher_template_id, d.template_params = assigned_tid, assigned_params

        route_step_ms = max(0.0, (time.perf_counter() - t_route0) * 1000 - er_extra_ms)
        d.latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        tier1_count = sum(1 for e in resolved_entities if str(e["tier"]).startswith("TIER_1"))
        tier2_count = sum(1 for e in resolved_entities if str(e["tier"]).startswith("TIER_2"))
        tier3_count = sum(1 for e in resolved_entities if str(e["tier"]).startswith("TIER_3"))
        paper_expansions = sum(1 for e in resolved_entities if "PAPER_INTRODUCES" in str(e["tier"]))
        d.routing_trace = {
            "entity_resolution": {
                "latency_ms": round(er_ms, 3),
                "tier1_count": tier1_count,
                "tier2_count": tier2_count,
                "tier3_count": tier3_count,
                "paper_expansions": paper_expansions,
                "resolved_entities": resolved_entities,
            },
            "routing": {
                "latency_ms": round(route_step_ms, 3),
                "router_model": d.router_model,
                "route": d.route.value,
                "original_route": d.original_route.value,
                "query_intent": d.query_intent.value,
                "confidence": d.confidence,
                "template_assigned_by": d.template_assigned_by,
                "cypher_template_id": d.cypher_template_id.value if d.cypher_template_id else None,
                "refused_at": refused_at,
                "unverified_subjects": list(d.unverified_subjects),
                "mentioned_models": list(d.mentioned_models),
                "subject_gate_source": d.subject_gate_source,
                "structural_upgrade": d.structural_upgrade,
                "structural_signals": list(d.structural_signals),
                "confidence_upgrade": d.fallback_triggered,
            },
            "vector_seeded_entry": {
                "triggered": bool(d.vector_seeded),
                "reason": vs_reason,
                "borrowed_entities": borrowed_entities,
            },
        }
        self._log(d)
        return d

    def _log(self, d: RoutingDecision) -> None:
        try:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.telemetry_path, "a", encoding="utf-8") as f:
                f.write(d.model_dump_json() + "\n")
        except OSError as exc:  # telemetry must never break retrieval
            logger.warning("Could not write routing telemetry: %s", exc)

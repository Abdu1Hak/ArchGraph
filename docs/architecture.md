# ArchGraph-RAG Architecture Reference

This document describes the full retrieval path, from a user question to a cited answer, with the parameters each stage uses. The [README](../README.md) has the project summary and benchmark results.

All figures are screenshots of the running web UI. [`scripts/report/capture_figures.py`](../scripts/report/capture_figures.py) captured them with a headless browser, and the raw `/query` response for each one sits next to it in [`figures/`](figures/). [`figures/manifest.json`](figures/manifest.json) records the commit, capture time and how each run was selected.

**Contents**
1. [Corpus and knowledge graph](#1-corpus-and-knowledge-graph)
2. [Ingestion](#2-ingestion)
3. [Runtime overview and flow patterns](#3-runtime-overview-and-flow-patterns)
4. [Stage reference](#4-stage-reference)
5. [Worked traces](#5-worked-traces)
6. [Parameter reference](#6-parameter-reference)
7. [Design decisions](#7-design-decisions)

---

## 1. Corpus and knowledge graph

The corpus is 35 arXiv papers (2017–2026), grouped into five layers of the LLM stack ([`corpus_35_papers.yaml`](../data/manifest/corpus_35_papers.yaml)):

| Layer | Papers | Examples |
|---|:---:|---|
| Core Transformer block and residuals | 7 | Transformer, Pre-LN, RMSNorm, SwiGLU, mHC, Engram, AttnRes |
| Attention and sparse compute | 7 | MQA, GQA, MLA (DeepSeek-V2), NSA, Gemma 3, DSA, DeepSeek-V4 |
| Scaling, context and pre-training | 7 | Kaplan scaling laws, RoPE, Chinchilla, YaRN, ProLong, DeepSeek-V3 |
| Post-training and RLVR reasoning | 8 | InstructGPT, Constitutional AI, DPO, PRM, DeepSeek-R1 (GRPO), DAPO, GSPO, OAPL |
| Inference systems and GPU kernels | 6 | PagedAttention, AWQ, SGLang, FlashAttention-3, EAGLE-3, FlashAttention-4 |

**Live index (Neo4j + pgvector):**

| Store | Contents |
|---|---|
| pgvector | 620 chunks (at most 18 core-body chunks per paper), 768-dim `gemini-embedding-001` vectors, `tsvector` for BM25, `entity_ids TEXT[]` per chunk |
| Neo4j nodes | 809 entities: 174 `BenchmarkOrDataset`, 144 `ArchComponent`, 111 `TrainingMethod`, 102 `Bottleneck`, 97 `ModelFamily`, 86 `HyperparameterOrMetric`, 55 `InferenceTechnique`, 40 `Paper` |
| Neo4j semantic edges | 559: `EVALUATED_ON` 159, `INTRODUCES` 121, `ADOPTS_COMPONENT` 74, `OUTPERFORMS_ON` 65, `CAUSES_BOTTLENECK` 39, `MITIGATES` 35, `MODIFIES_HYPERPARAMETER` 23, `REQUIRES` 18, `EXTENDS` 12, `CITES_INSPIRED_BY` 10, `REPLACES_IN` 3 |
| Neo4j provenance edges | 6,002 `MENTIONED_IN`, 620 `IN_PAPER` |

The graph is sparse, with about 0.7 semantic edges per entity. Half of the semantic edges are benchmark (`EVALUATED_ON`) or paper-introduction (`INTRODUCES`) links. The lineage relations that multi-hop questions depend on are rare: `EXTENDS` has 12 edges and `REPLACES_IN` has 3. This explains why the vector lane runs on every query and why its hits are fed back into the graph as seeds (Section 4).

![Full 35-paper graph with the L10 winning paths highlighted](figures/l10_graph_full.png)
*The full graph in the UI's "Full 35-Paper Graph" view, with the eight selected hops of the L10 trace highlighted. Node colour is entity type.*

### The shared key

Neo4j and pgvector are joined by one deterministic key, produced in [`chunker.py`](../src/ingestion/chunker.py), so neither store needs a translation table:

```text
{paper_id}::s{section_idx:02d}::c{chunk_idx:02d}      e.g. deepseek_2024_v2::s02::c00
```

- **Graph to text.** Every Neo4j relationship stores `source_chunk_ids` and `evidence_quotes`. Once traversal has chosen paths, `fetch_chunks_by_ids()` loads those exact paragraphs from PostgreSQL in one primary-key query.
- **Text to graph.** Every pgvector row stores `entity_ids`. When vector search returns a chunk, its entities become entry seeds into Neo4j.

## 2. Ingestion

[`pipeline.py`](../src/ingestion/pipeline.py) builds both stores one paper at a time.

1. **Core-body filtering.** `pymupdf4llm` converts each PDF to Markdown. Equations and tables are kept whole, and trailing sections (References, Acknowledgments, Appendices) are dropped. Each paper is capped at 18 chunks.
2. **Structured extraction.** One `gemini-3.5-flash-lite` call per chunk, with results cached in SQLite by content hash. Output is constrained by the Pydantic enums in [`ontology.py`](../src/schema/ontology.py) (8 entity types, 12 relation types), and every triple must carry a short verbatim `evidence_quote`.
3. **Entity resolution and graph commit.** [`entity_resolver.py`](../src/ingestion/entity_resolver.py) normalizes aliases. Guards stop version or precision variants from merging (DeepSeek-V2 vs V3, FP8 vs BF16), and so do contrastive siblings (Pre-LN vs Post-LN). Entities are then merged into Neo4j with `MENTIONED_IN` and `IN_PAPER` links.
4. **Embedding and tagging.** One batched embedding call per paper. Text, the HNSW vector, the `tsvector` and the resolved `entity_ids` are written to pgvector.

Extraction quality has not been measured. No sample of extracted triples has been hand-checked for precision or recall.

## 3. Runtime overview and flow patterns

`GraphVectorEngine.retrieve()` ([`engine.py`](../src/retrieval/engine.py)) runs the vector lane before graph traversal, because the top vector hits seed the graph lane. The two lanes depend on each other and do not run in parallel.

![Full architecture view for the L10 query](figures/l10_flow_full.png)
*"Full Architecture" view for benchmark question L10. Every stage is drawn: stages on the active path are lit, and stages this query skipped are dimmed. The numbered blocks match the stage reference in Section 4.*

Every response carries a `flow_pattern` label, assigned by `_flow_pattern()` in priority order (the first match wins):

| Pattern | Code | Condition | Graph work | Example capture |
|:---:|---|---|---|---|
| 6/6 | `REFUSAL_SHORT_CIRCUIT` | Route is `OUT_OF_SCOPE` (unsupported domain, or a named model is not in the corpus) | None. 0 Neo4j, 0 pgvector, 0 generator calls | [L21](figures/l21_flow.png) |
| 5/6 | `VECTOR_ONLY_FAST` | No Cypher template assigned (high-confidence single lookup) | None | [scaled dot-product attention](figures/ex_vector_fast_flow.png) |
| 4/6 | `AGGREGATION_SHORT_CIRCUIT` | Template is T5 and the T6 cascade did not fire | T5 global scan only; bridging and PPR are skipped | [L17](figures/l17_flow.png) |
| 2/6 | `HYBRID_TWO_TURN` | The evidence-gap check triggered a second pass | Full graph lane plus one gap pass | [L10](figures/l10_flow.png), [L05](figures/l05_flow.png) |
| 3/6 | `VECTOR_SEEDED_T6` | 0 question entities resolved, so T6 is seeded from vector-chunk entities | T6, bridging, PPR | Not observed |
| 1/6 | `HYBRID_DIRECT` | Everything else | T1–T4 (+T6 if weak), bridging, PPR, path ranking | [norm placement](figures/ex_norm_placement_flow.png) |

In the 24-question live benchmark, ArchGraph-RAG used pattern 1/6 on 12 questions, 2/6 on 7, 6/6 on 4 and 4/6 on 1. Patterns 3/6 and 5/6 never occurred, and pattern 3/6 has not appeared in any capture. A vector-seeded query that also triggers the gap check is labelled 2/6, because 2/6 is checked before 3/6.

## 4. Stage reference

Stage numbers match the blocks in the UI flow view.

![Stages 1 to 3 for L10](figures/l10_flow_1_query_router.png)

### Stage 2: entity resolver and linker

Entity resolution runs before the router LLM. It maps question phrases to Neo4j nodes that pass `graph.has_entity(id)`, and it separates same-name entities of different types (`arch_component::transformer` vs `model_family::transformer`).

| Tier | Method | Cost | Notes |
|---|---|---|---|
| T1 | Exact alias scan against the normalized alias index (`"MLA"` → `arch_component::multi_head_latent_attention`) | 0 API calls | Ordered by first appearance in the question |
| T1·paper | Paper-title linking (*"Attention Is All You Need"* → `paper::vaswani_2017_transformer`) | 0 | `INTRODUCES` expansion fires only when no concrete concept was resolved; otherwise 7+ introduced concepts would pollute the templates |
| T2 | Fuzzy lexical match of up to 8 noun phrases against entity names | 0 | Guarded by `has_version_conflict`, dense-vs-MoE scale and `is_contrastive_sibling` |
| T3 | Cosine match of remaining phrases to entity descriptions, threshold ≥ 0.78 | 1 batched embed call | Same guards as T2 |

Entities the router LLM emits are resolved the same way before template slots are validated.

### Stage 3: router and subject gate

`GeminiRouterLLM.classify()` ([`router_llm.py`](../src/retrieval/router_llm.py)) makes one structured JSON call. In live mode there is no heuristic fallback. The output (`RouterLLMOutput`) contains:

- `query_intent`: `SINGLE_FACT_DEFINITION`, `LINEAGE_MULTI_HOP`, `MODEL_OR_COMPONENT_COMPARISON`, `BOTTLENECK_TRACE`, `CORPUS_AGGREGATION`, `UNSTRUCTURED_GRAPH_EXPLORATION` or `UNSUPPORTED_DOMAIN`
- `route`: `VECTOR_ONLY`, `GRAPH_ONLY`, `HYBRID_PARALLEL` or `OUT_OF_SCOPE`
- `confidence`, `graph_subquery`, `vector_subquery`, `cypher_template_id` plus `template_params`, and `mentioned_models`

Deterministic checks run after the LLM call:

1. **Template validation.** An LLM-assigned template must pass `validate_params()`, and every bound `entity_id` must exist in the graph. If either check fails, `_select_template()` picks a template (`template_assigned_by` is `llm`, `heuristic_fallback` or `none`).
2. **Subject gate** ([`subject_gate.py`](../src/retrieval/subject_gate.py)). If any model in `mentioned_models` fails `vector_store.text_exists()`, the route becomes `OUT_OF_SCOPE`.
3. **Confidence floor.** A confidence below 0.78 upgrades the route to `HYBRID_PARALLEL`.
4. **Structural upgrade.** Bridge cues, multi-clause questions, or entities in disconnected graph components (found with Union-Find) upgrade `VECTOR_ONLY` to `HYBRID_PARALLEL`.

**Cypher templates** ([`cypher_templates.py`](../src/retrieval/cypher_templates.py)). Entity IDs, filters and limits are passed as Neo4j `$params`. LLM output is never spliced into Cypher text.

| ID | Name | Start nodes | Traversal | Hops / cap | Post-processing |
|---|---|---|---|---|---|
| T1 | `COMPONENT_LINEAGE` | First component, technique or training-method entity, else `ids[0]` | Undirected over 9 semantic relations (excludes `INTRODUCES`, `IN_PAPER`, `MENTIONED_IN`, `CITES_INSPIRED_BY`) | 1..3, `LIMIT 50` | Cascades to T6 if empty or missing a named entity |
| T2 | `MODEL_ARCHITECTURE_DIFF` | First 2 `model_family::*` entities | Directed outgoing over 8 relations | 1, `LIMIT 50` | `shared` / `only_a` / `only_b` computed in Python |
| T3 | `BOTTLENECK_SOLVERS` | First `bottleneck::*` entity, else `ids[0]` | Undirected over `MITIGATES`, `CAUSES_BOTTLENECK`, `ADOPTS_COMPONENT`, `REQUIRES`, `EXTENDS` | 1..3, `LIMIT 50` | Cascades to T6 if weak |
| T4 | `BRIDGE_PATH_2_TO_3_HOP` | `ids[0]` ↔ `ids[-1]` | Undirected `allShortestPaths`, excluding provenance edges | 1..3, `LIMIT 50` direct / `LIMIT 10` per bridging pair | Cascades to T6 if weak |
| T5 | `CORPUS_AGGREGATION` | Global scan by `$relation_type` (+ optional `$category`, `$min_year`, single anchor) | Directed outgoing, 1 hop | 200 (max 500) | Python filter for anchor reachability and `min_sources ≥ 2`, then counts |
| T6 | `DYNAMIC_SUBGRAPH_FALLBACK` | All resolved non-paper entities (cap 20), or vector-chunk `entity_ids` if none resolved | Undirected, excludes provenance edges | 1..2, `LIMIT 50` | `_rerank_hops()` keeps the top 2 hops per seed, capped at `max(8, 2 × seeds)` |

![Graph and vector lanes for L10](figures/l10_flow_2_lanes.png)
*Stages 3a–3d (graph lane, left) and 4a–4d (vector lane, right) for L10. The dashed cyan arrows carry Endpoint B and Seed B from the reranker into the graph lane.*

### Stages 4a–4d: vector and lexical lane

The vector lane runs on every in-scope query, including `GRAPH_ONLY` routes.

| Stage | Method | Output |
|---|---|---|
| 4a Dense | `vector_subquery` embedded with `gemini-embedding-001` (SQLite-cached), pgvector HNSW | Top 20 |
| 4b BM25 | PostgreSQL `tsvector` GIN index, `ts_rank_cd`. Catches acronyms, hyperparameters and math tokens | Top 20 |
| 4c RRF | Reciprocal Rank Fusion, `rrf_k = 60` | Top 15 |
| 4d Rerank | `GeminiApiReranker` ([`reranker.py`](../src/stores/reranker.py)) scores all 15 passages in one batched JSON call | Top `vector_top_k` (6 in the L10 capture) |

Dense, BM25 and RRF run as a single SQL CTE (`funnel_trace`). Offline CI swaps the reranker for a deterministic `TokenInteractionReranker`, which weights the `[Paper: Title]` segment at 0.20× so a famous title cannot crowd out the chunk that actually answers the question.

**Cross-lane outputs.** Entities on the top 2 reranked chunks become Endpoint B for bridging. Entities on the top 3 become Seed B for PPR.

### Stage 3a: primary template and T6 cascade

The selected template runs with `limit = 50`. T1–T4 run one query from a single root (T4 bridges only `ids[0]` and `ids[-1]`), so `_is_weak()` checks whether the paths are empty or miss any resolved non-paper entity. If they do, T6 runs over all resolved seeds and its paths are added (the "T6 Cascade +10" badge).

### Stage 3b: goal-directed endpoint bridging

T1–T4 only traverse between entities the question names. When a question implies an unnamed target, such as "which DeepSeek model was trained with GRPO without SFT?" (the answer, DeepSeek-R1-Zero, is never named), Endpoint B acts as the destination.

- Endpoint A is the question's entities. Endpoint B is the top-2 chunk entities minus anything already in A.
- T4 runs on each A × B pair, capped at `endpoints_a[:3] × endpoints_b[:4]` = 12 pairs with `LIMIT 10` each. Paths already found in 3a are deduplicated by edge-sequence signature.
- An unreachable pair returns zero paths without failing. Longer links are left to PPR.

### Stage 3c: HippoRAG personalized PageRank

[`ppr.py`](../src/retrieval/ppr.py) runs one sparse `nx.pagerank` pass (about 2 ms in memory, cached while node and edge counts are unchanged).

- **Edge weights.** `IN_PAPER` and `MENTIONED_IN` get 0, because otherwise any two concepts in the same paper sit 2 hops apart. `INTRODUCES` gets 0.35 to damp paper-hub shortcuts. The other semantic edges get 1.0 forward and 0.75 reverse.
- **Personalization (`alpha = 0.85`).** Endpoint A seeds get 1.0 and Seed B entities get 0.6.
- **Effect.** A node between both endpoints (for example MLA, between DeepSeek-V3 and the KV cache) collects mass from both sides. Hubs lose mass to 1/N fan-out and the 0.35 damper.
- **Path extraction.** Take the top 12 active nodes plus the seeds, and score each edge by `weight × sqrt(score(u) × score(v))`. Form 1- and 2-hop candidates: a 2-hop path linking A to B gets a 1.25× bonus, and a path whose two ends are both seeds gets 1.15×. The top 5 unique paths are merged.

Louvain community summaries (Microsoft GraphRAG) were left out on purpose. Multi-document summaries blur exact formulas and precision qualifiers, and they lose per-hop `chunk_id` provenance.

**Path-pool ceiling for a large query (4 question entities, 5 vector entities):**

| Source | Cap | Ceiling | Typical unique paths | Max hops |
|---|---|:---:|:---:|:---:|
| Primary template | 1 query, `LIMIT 50` | 50 | 5–20 | 3 |
| T6 cascade | `max(8, 4 × 2)` | 8 | 0–8 | 1 |
| Endpoint bridging | 12 pairs × `LIMIT 10` | 120 | 2–15 | 3 |
| PPR | `top_k = 5`, `max_hops = 2` | 5 | 1–5 | 2 |
| Combined (deduplicated) | | 183 | 15–45 | 1–3 |

### Stage 3d: path verbalization, selection and chunk fetch

- Each hop is verbalized as `"{source} {relation} {target}. {evidence_quotes}"`. Ranking 15–45 paths takes about 1–7 ms on CPU with no LLM calls ([`verbalizer.py`](../src/retrieval/verbalizer.py)).
- Path score: `raw_score(query, path) − 0.25 × max(one_hop_scores) × (len(path) − 1)`. The top 15 form the pool.
- Greedy selection picks up to 3 paths, maximizing `norm_base_score + 0.25 × uncovered_entity_ratio + 0.15 × uncovered_clause_term_ratio − 0.30 × max_edge_jaccard − 0.20 × max_chunk_jaccard`.
- The selected paths' `source_chunk_ids` are fetched in one batch. For each distinct hop, the chunk that best supports it (scored against question plus verbalized hop) is kept, and the result is backfilled to `graph_top_k = 3`.

![Evidence-gap gate, turn 2 and context merge for L10](figures/l10_flow_3_gap_context.png)

### Stage 4.5: evidence-gap check and turn 2

[`EvidenceGapRefiner`](../src/retrieval/evidence_gap.py) checks the pass-1 evidence before context is assembled. It is capped at `HARD_MAX_TURNS = 2`, meaning at most one extra pass, and never runs on refusals. Any one of four conditions triggers turn 2:

1. **Missing symbol or equation.** The question has math tokens or asks for an equation, and no pass-1 chunk contains them.
2. **Missing named entity.** An entity named in the question appears in no pass-1 text or `entity_ids`.
3. **Unexplored bridge.** A cue such as "predecessor" or "distilled", where the model mentioned in passing has no retrieved specification.
4. **Missing clause or quantity.** A compound sub-clause, or a "how many / how much / how long" question, has no coverage.

Turn 2 runs one hybrid search on a synthesized `gap_query` (excluding pass-1 IDs) and one PPR pass seeded with the gap entities, then merges any new supporting chunks.

### Stage 5: score-deduplicated context

- Vector scores (already in [0, 1]) and min-max normalized graph scores are put on one scale.
- Chunks are merged by `chunk_id`. A chunk found by both lanes gets a +0.05 bonus. That is enough to break ties but cannot lift a weak chunk above a strong one.
- Up to 6 passages are assembled. Graph facts come first (direction-aware verbalization, per-hop quoted evidence, `Corpus aggregate:` bullets, each with an inline `[chunk_id]`), followed by text passages.
- The citation whitelist `allowed_chunk_ids` is the union of passage IDs, graph-fact IDs and template source IDs.

![Generator and citation gate for L10](figures/l10_flow_4_generator.png)

### Stage 6: generator and citation gate

1. **Short-circuit.** An `OUT_OF_SCOPE` decision refuses with zero generator calls. An empty `allowed_chunk_ids` abstains (`INSUFFICIENT_TEXT`).
2. **Generation.** The generator must cite a `[chunk_id]` for each substantive claim. It may give a partial answer if it states what is missing.
3. **Gate ladder** ([`citation_validator.py`](../src/generation/citation_validator.py)): `generate → validate → repair → crop → fallback → deliver`.
   - *validate:* no invented IDs, every cited ID resolves in PostgreSQL, and no uncited claims.
   - *repair* (at most once): the sentence-level errors and the allowed IDs are sent back to the generator.
   - *crop:* only the failing sentences are dropped, provided at least one valid claim remains.
   - *fallback:* if no valid claim remains, an extractive answer is built from cited graph facts and the top passage.
   - *deliver:* returns `PASS`, `REPAIRED_PASS`, `CROPPED`, `EXTRACTIVE_FALLBACK`, `Abstained` or `Refused`.

## 5. Worked traces

All traces below are from captured live runs. The numbers come from the saved responses in [`figures/`](figures/).

### L10: three-hop alignment chain (pattern 2/6)

*"Trace the alignment chain from InstructGPT (PPO) → Constitutional AI (RLAIF) → DPO → DeepSeek-R1 (GRPO): which feedback or critic bottlenecks were removed at each step?"*

| Stage | What happened |
|---|---|
| 2 Resolver | 8 entities: 7 via T1 aliases (InstructGPT, PPO, Constitutional AI, RLHF, DPO, DeepSeek-R1, GRPO), 1 via T3 semantic match (`efficiency bottleneck`) |
| 3 Router | `GRAPH_ONLY`, intent `BOTTLENECK_TRACE`, confidence 0.98, LLM-assigned `T3_BOTTLENECK_SOLVERS`; subject gate passed |
| 3a Template | T3 returned 45 paths; `_is_weak()` fired the T6 cascade (+10 paths) |
| 4a–4d Vector | Dense and BM25 top hits from DeepSeek-R1 and Constitutional AI; reranker kept 6 and exported 7 Endpoint B entities |
| 3b Bridging | Endpoint A {InstructGPT, PPO, Constitutional AI} × Endpoint B {Mixture-of-Experts, Dataset Size, Chinchilla, Reinforcement Learning}: +3 bridge paths |
| 3c PPR | 8 A seeds + 8 B seeds; GRPO scored highest (0.069); +2 paths |
| 3d Selection | 62-path pool → 3 paths (3-hop, 1-hop, 1-hop) covering 8 entities; 75 chunk IDs fetched, 3 kept |
| 4.5 Gap | Pass 1 missed `training_method::dpo`, `model_family::deepseek_r1` and `training_method::grpo`; turn 2 added +3 vector chunks and +2 PPR paths |
| 5 Context | 6 vector + 3 graph candidates, 2 duplicates merged, 6 final passages |
| 6 Gate | 5 of 6 passages cited, 4 valid claims, `PASS` without repair |
| Cost | 4 API requests, 9,282 tokens, 8.98 s (routing 1.8 s, retrieval 5.1 s, generation 2.1 s) |

![L10 answer](figures/l10_answer.png)

The router's template choice for this question varies between runs. In three captures it chose `T1_COMPONENT_LINEAGE` twice and `T3_BOTTLENECK_SOLVERS` once. The T3 run shown here gave the most complete answer and was selected for the figures. The benchmark run used T1 and also passed. The T1 captures gave a more hedged answer that opened with "the retrieved passages do not contain enough evidence to fully trace…".

### L21: refusal short-circuit (pattern 6/6)

*"Describe the exact speculative decoding tree width and RLVR critic loss inside OpenAI o1 / o3."*

The resolver linked `Speculative Decoding` and `cross-entropy loss`. The router returned `UNSUPPORTED_DOMAIN`. The subject gate found that "OpenAI o3" is not in the indexed text and refused. Neo4j, pgvector and the generator received 0 calls.

![L21 refusal flow](figures/l21_flow.png)

### L17: aggregation failure (pattern 4/6)

*"Which architectural components show up in more than one model family across this 35-paper corpus?"*

The router chose `T5_CORPUS_AGGREGATION`, so bridging and PPR were skipped. The answer was "not enough evidence". With only 74 `ADOPTS_COMPONENT` edges spread across 97 model families, the `min_sources ≥ 2` filter has little to work with. In the benchmark, the ReAct baseline answered this question correctly. See the [flow capture](figures/l17_flow.png) and [answer](figures/l17_answer.png).

### Guardrail behaviors (from development runs, not captured)

- **Unindexed subject.** "What context length does Gemini 1.5 Pro support…?" is refused by the subject gate because "Gemini 1.5" is not in the indexed text.
- **False premise.** "How many KV heads does LLaMA-1 use in its GQA layers?" The router may pick `VECTOR_ONLY`, but `llama_1` and `gqa` fall in disconnected graph components, so the structural upgrade forces `HYBRID_PARALLEL` and retrieves the passage stating that LLaMA-1 uses standard MHA.
- **Paper-title flooding.** For the Post-LN → Pre-LN → Pre-RMSNorm question, weighting the `[Paper: Attention Is All You Need]` segment at 1.0× let the 2017 paper fill the top-3 vector chunks, even though the warm-up explanation is in `xiong_2020_preln::s01::c00`. Down-weighting the title to 0.20× fixed this in offline mode.

## 6. Parameter reference

| Parameter | Value | Location |
|---|---|---|
| Router confidence floor | 0.78 | `router.py` `CONFIDENCE_FLOOR` (`QueryRouter`) |
| Tier-3 semantic link threshold | 0.78 | `router.py` `min_semantic_sim` (`QueryRouter`) |
| Dense / BM25 candidates | 20 / 20 | `pgvector_store.py` |
| RRF `k`, fused pool | 60, 15 | `pgvector_store.py` |
| Reranked passages kept | `vector_top_k` (default 3; 6 in the live UI captures). Top 3 export Seed B, top 2 export Endpoint B | `engine.py` |
| Template `LIMIT` | 50 (T5: 200, max 500) | `cypher_templates.py` |
| Bridging pairs | `endpoints_a[:3] × endpoints_b[:4]`, `LIMIT 10` each | `router.py` |
| PPR `alpha`, seed weights | 0.85; A = 1.0, B = 0.6 | `ppr.py` |
| PPR edge weights | provenance 0, `INTRODUCES` 0.35, semantic 1.0 forward / 0.75 reverse | `ppr.py` |
| PPR path bonuses | A↔B 2-hop 1.25×, seed↔seed 1.15×; top 5 paths | `ppr.py` |
| Path length penalty | 0.25 × max one-hop score × (hops − 1) | `router.py` |
| Diversity weights | +0.25 entity coverage, +0.15 clause coverage, −0.30 edge Jaccard, −0.20 chunk Jaccard | `router.py` |
| Graph chunks kept | `graph_top_k = 3` | `engine.py` |
| Evidence-gap turns | `HARD_MAX_TURNS = 2` | `evidence_gap.py` |
| Dual-lane bonus | +0.05 | `synthesizer.py` |
| Max context passages | 6 | `synthesizer.py` |
| Citation repair attempts | 1 | `citation_validator.py` |

These values were tuned by hand on development questions. No ablation has measured the contribution of individual parameters.

## 7. Design decisions

| Decision | Chosen | Alternative | Reason |
|---|---|---|---|
| Multi-hop strategy | Bounded Cypher templates + PPR + at most 2 turns | Free-form ReAct loop | 3.08 average LLM calls (max 4) vs 5.96 (max 11) for ReAct in the live benchmark. ReAct won L17 and had higher context precision. |
| Subject gate | LLM-extracted `mentioned_models` checked against corpus text | Regex model-name rules | The regex rules needed a new exception for each question set |
| Vector round trips | One SQL CTE for dense, BM25 and RRF | Separate queries | Removes 4 database round trips per query |
| Reranker | `GeminiApiReranker`, one batched call | Local ONNX cross-encoder, token-interaction reranker | In development tests the ONNX model was slower (about 2.7 s vs 1.1 s), and the token-interaction reranker (about 90 ms) missed evidence on two questions |
| Global context | PPR + T5 aggregation | Louvain community summaries | Summaries lose exact formulas, precision qualifiers and per-hop provenance |
| Coreference | Opt-in, triggered by the frontend only for follow-up phrasing | Always rewrite | No added cost for standalone questions |
| Citation handling | validate → repair → crop → extractive fallback | Trust the generator | 100% valid citations across all four systems in the benchmark |
| LightRAG baseline | Not run | Include it | Its retrieval is 1-hop dual-level, so it was judged unlikely to compete on multi-hop questions. This was not tested. |

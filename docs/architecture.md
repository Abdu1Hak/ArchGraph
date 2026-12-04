# ArchGraph Architecture Reference

Retrieval path from question to cited answer, with the parameters each stage uses. Project summary and benchmark results: [README](../README.md). Figures are screenshots of the web UI captured by [`capture_figures.py`](../scripts/report/capture_figures.py), with the raw `/query` response beside each in [`figures/`](figures/).

**Contents:** [1. Corpus and graph](#1-corpus-and-graph) · [2. Ingestion](#2-ingestion) · [3. Runtime flow](#3-runtime-flow) · [4. Stage reference](#4-stage-reference) · [5. Parameters](#5-parameters) · [6. Design decisions](#6-design-decisions)

---

## 1. Corpus and graph

**Corpus.** 35 arXiv papers (2017–2026), five layers ([`corpus_35_papers.yaml`](../data/manifest/corpus_35_papers.yaml)):

| Layer | Papers | Examples |
|---|:---:|---|
| Transformer block and residuals | 7 | Transformer, Pre-LN, RMSNorm, SwiGLU |
| Attention and sparse compute | 7 | MQA, GQA, MLA, NSA, DSA |
| Scaling, context, pre-training | 7 | Kaplan, RoPE, Chinchilla, YaRN, ProLong |
| Post-training and RLVR | 8 | InstructGPT, Constitutional AI, DPO, GRPO, DAPO |
| Inference systems and kernels | 6 | PagedAttention, AWQ, SGLang, FlashAttention-3, EAGLE-3 |

**Stores.**

| Store | Contents |
|---|---|
| pgvector | 620 chunks (≤ 18 core-body chunks per paper), 768-d `gemini-embedding-001`, `tsvector` for BM25, `entity_ids TEXT[]` per row |
| Neo4j nodes | 809 typed entities (8 types) + 620 `Chunk` nodes |
| Neo4j edges | ~6,600 entity edges: 559 semantic relations (12 types) and 6,002 `MENTIONED_IN` entity→chunk links; plus 620 `IN_PAPER` |

**Shared key** ([`chunker.py`](../src/ingestion/chunker.py)): `{paper_id}::s{section:02d}::c{chunk:02d}`. Graph edges store `source_chunk_ids` + `evidence_quotes`; vector rows store `entity_ids`. Graph→text is one primary-key fetch; text→graph is a seed lookup.

**Topology.** Semantic edges are sparse (~0.7 per entity; `EXTENDS` 12, `REPLACES_IN` 3). Mention links are dense and connect the two gold chunks of 85% of hidden-hop benchmark questions through the bridge entity, against 26% via semantic edges ([`graph_reachability.py`](../scripts/benchmark/v2/graph_reachability.py)). Retrieval therefore uses both: semantic edges for typed paths, mention links for cross-paper expansion.

![Full 35-paper graph](figures/l10_graph_full.png)

## 2. Ingestion

[`pipeline.py`](../src/ingestion/pipeline.py), per paper:

1. **Core-body filter.** `pymupdf4llm` → Markdown; equations and tables kept whole; References/Appendices dropped; cap 18 chunks.
2. **Extraction.** One `gemini-3.5-flash-lite` call per chunk, SQLite-cached by content hash, constrained to the [`ontology.py`](../src/schema/ontology.py) enums; every triple carries a verbatim `evidence_quote`.
3. **Entity resolution.** [`entity_resolver.py`](../src/ingestion/entity_resolver.py) merges aliases with version, precision and contrastive-sibling guards (DeepSeek-V2 ≠ V3, FP8 ≠ BF16, Pre-LN ≠ Post-LN); writes `MENTIONED_IN` / `IN_PAPER`.
4. **Indexing.** Batched embeddings; text, HNSW vector, `tsvector` and `entity_ids` written to pgvector.

## 3. Runtime flow

`GraphVectorEngine.retrieve()` ([`engine.py`](../src/retrieval/engine.py)). The vector lane runs first; its top-passage entities seed the graph lane.

```text
question
 └─ 2  entity resolution (alias → fuzzy → embedding)
 └─ 3  LLM router + subject gate ──► OUT_OF_SCOPE → refuse (0 retrieval, 0 generation)
 └─ 4a-d vector lane: dense 20 + BM25 20 → RRF 20 → rerank → top 6      (raw question)
 │        └─ entities of top passages → Endpoint B / Seed B
 └─ 3a-d graph lane: Cypher template (+T6 cascade) → endpoint bridging → PPR → path selection → ≤ 8 chunks
 └─ 3e  mention-link expansion: rare shared entities → ≤ 10 chunks in other papers
 └─ 4.5 evidence-gap check → optional single turn-2 pass
 └─ 5  pool rerank: vector top 20 + graph + expansion (~30-40) → 6 passages
 └─ 6  generator (answer each part, cite every claim) → citation gate
```

**Flow patterns** (`_flow_pattern()`, first match wins):

| Pattern | Code | Condition |
|:---:|---|---|
| 6/6 | `REFUSAL_SHORT_CIRCUIT` | Route `OUT_OF_SCOPE` |
| 5/6 | `VECTOR_ONLY_FAST` | No Cypher template |
| 4/6 | `AGGREGATION_SHORT_CIRCUIT` | T5 without T6 cascade (bridging, PPR skipped) |
| 2/6 | `HYBRID_TWO_TURN` | Evidence-gap pass triggered |
| 3/6 | `VECTOR_SEEDED_T6` | No question entity resolved; T6 seeded from vector entities |
| 1/6 | `HYBRID_DIRECT` | Otherwise |

![Full architecture view](figures/l10_flow_full.png)

## 4. Stage reference

Stage numbers match the UI flow view.

### 2. Entity resolution
| Tier | Method | Cost |
|---|---|---|
| T1 | Exact alias index; paper-title linking (`INTRODUCES` expansion only if no concept resolved) | 0 calls |
| T2 | Fuzzy lexical match, ≤ 8 noun phrases; version / scale / sibling guards | 0 calls |
| T3 | Embedding cosine to entity descriptions, ≥ 0.78 | 1 batched embed |

### 3. Router and subject gate
One structured-JSON call ([`router_llm.py`](../src/retrieval/router_llm.py)) → `query_intent`, `route`, `confidence`, sub-queries, `cypher_template_id` + params, `mentioned_models`. Then deterministic checks:
- **Template validation:** `validate_params()` and `graph.has_entity()`; else `_select_template()`.
- **Subject gate** ([`subject_gate.py`](../src/retrieval/subject_gate.py)): a mentioned model absent from corpus text → `OUT_OF_SCOPE`.
- **Upgrades:** confidence < 0.78, bridge cues, multi-clause or disconnected entities (Union-Find) → `HYBRID_PARALLEL`.

**Cypher templates** ([`cypher_templates.py`](../src/retrieval/cypher_templates.py)), all parameterised (`$params`; no LLM text in Cypher):

| ID | Purpose | Traversal | Cap |
|---|---|---|---|
| T1 | Component lineage | Undirected, 9 semantic relations, 1..3 hops | 50 |
| T2 | Model architecture diff | Outgoing, 1 hop, shared / only-A / only-B | 50 |
| T3 | Bottleneck solvers | `MITIGATES`, `CAUSES_BOTTLENECK`, `ADOPTS_COMPONENT`, `REQUIRES`, `EXTENDS`, 1..3 | 50 |
| T4 | Bridge path | `allShortestPaths`, 1..3 | 50 (10 per bridging pair) |
| T5 | Corpus aggregation | Global scan by relation, `min_sources ≥ 2` | 200 |
| T6 | Dynamic subgraph fallback | Undirected from all seeds, 1..2 | 50 |

### 4a–4d. Vector lane
| Stage | Method | Output |
|---|---|---|
| 4a Dense | Raw question, `gemini-embedding-001`, HNSW | 20 |
| 4b BM25 | `tsvector` GIN, `ts_rank_cd` | 20 |
| 4c RRF | `rrf_k = 60` (one SQL CTE for 4a-4c) | 20 |
| 4d Rerank | `GeminiApiReranker`: one batched call, 2,000 chars per passage, multi-part / hidden-hop prompt | 6 |

Cross-lane: top-2 passage entities → Endpoint B; top-3 → PPR Seed B.

### 3a. Template + T6 cascade
`_is_weak()`: no paths, or a resolved entity missing from them → T6 over all seeds, paths merged.

### 3b. Endpoint bridging
T4 on `question_entities[:3] × endpoint_B[:4]` (`LIMIT 10` each); reaches targets the question never names. Deduplicated by edge signature.

### 3c. Personalised PageRank
[`ppr.py`](../src/retrieval/ppr.py), `alpha = 0.85`; seeds A = 1.0, B = 0.6. Edge weights: provenance 0, `INTRODUCES` 0.35, semantic 1.0 / 0.75 reverse. Path score `w × √(s(u)·s(v))`, bonuses A↔B 1.25×, seed↔seed 1.15×; top 5 paths.

### 3d. Path selection and chunk fetch
Verbalised hops scored lexically with hop penalty `0.25 × max_1hop × (hops − 1)`; greedy diversity selection of 3 paths (entity / clause coverage vs edge / chunk Jaccard); one best chunk per hop, backfilled to `graph_top_k = 8`.

### 3e. Mention-link expansion
[`mention_expansion.py`](../src/retrieval/mention_expansion.py). From the top 6 passages, follow entities with document frequency 2–15 that the question does not name:
`score(c) = Σ_seeds Σ_shared e  (1 / (1 + rank_s)) · idf(e) · (1.5 if c in another paper)`.
Top 10 candidates join the pool, each prefixed `[Graph link: mentions X, also in the passage from "Y"]`. No LLM calls.

### 4.5. Evidence-gap check
[`evidence_gap.py`](../src/retrieval/evidence_gap.py), `HARD_MAX_TURNS = 2`. Triggers on a missing symbol/equation, named entity, bridge cue or sub-clause/quantity; turn 2 = one hybrid search on a `gap_query` + one PPR pass.

### 5. Pool rerank
One reranker call over the union of vector top 20, graph chunks and expansion candidates (cap 40; expansion candidates always kept); best 6 become the passages. Graph facts are verbalised above the passages; the citation whitelist is passages ∪ fact IDs ∪ template source IDs.

### 6. Generation and citation gate
- **Prompt (v2):** answer each part separately, connect an entity named in one passage to its facts in another, name a missing part rather than declining; `[chunk_id]` on every claim.
- **Gate** ([`citation_validator.py`](../src/generation/citation_validator.py)): `generate → validate → repair (×1) → crop → extractive fallback → deliver`. Statuses: `PASS`, `REPAIRED_PASS`, `CROPPED`, `EXTRACTIVE_FALLBACK`, `Abstained`, `Refused`.
- **UI:** citations render as numbered superscripts, with the chunk tags listed under the answer.

## 5. Parameters

| Parameter | Value | Location |
|---|---|---|
| Router confidence floor / T3 link threshold | 0.78 / 0.78 | `router.py` |
| Dense, BM25, RRF depth | 20, 20, 20 (`rrf_k = 60`) | `pgvector_store.py`, `engine.py` (`vector_candidate_k`) |
| Reranker | 40 candidates, 2,000 chars, prompt v2 | `api/main.py` (`RagService.live`) |
| Vector / graph chunks per lane | 6 / 8 | `QueryRequest` |
| Template `LIMIT` | 50 (T5 200) | `cypher_templates.py` |
| Bridging pairs | 3 × 4, `LIMIT 10` | `engine.py` |
| PPR | `alpha 0.85`, A 1.0 / B 0.6, top 5 paths | `ppr.py` |
| Mention expansion | seeds 6, df 2–15, cross-paper 1.5×, top 10 | `mention_expansion.py` |
| Pool rerank | vector top 20 + graph + expansion → 6 | `engine.py` (`pool_rerank`) |
| Evidence-gap turns | ≤ 2 | `evidence_gap.py` |
| Citation repairs | 1 | `citation_validator.py` |

## 6. Design decisions

| Decision | Chosen | Over | Reason |
|---|---|---|---|
| Multi-hop control | Bounded templates + PPR + ≤ 2 turns | ReAct loop | 3–4 LLM calls per query, fixed upper bound |
| Cross-paper hops | Mention-link expansion | Re-extracting more relations | Mention links already connect 85% of hidden hops; no extra extraction cost |
| Final selection | One pool rerank | Per-lane quotas + score merge | Lanes score on different scales; quotas dropped evidence already found |
| Subject gate | LLM `mentioned_models` checked against corpus text | Regex rules | No per-dataset exceptions |
| Vector round trips | One SQL CTE | Separate queries | 4 fewer DB round trips |
| Global context | PPR + T5 aggregation | Community summaries | Summaries lose formulas and per-hop provenance |
| Citations | validate → repair → crop → fallback | Trust the generator | 100% valid citations in benchmarks |

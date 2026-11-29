# ArchGraph-RAG: What Actually Works for Multi-Hop Questions over LLM Papers

I built a retrieval system over 35 LLM-architecture papers (2017–2026) that combines a Neo4j knowledge graph with a pgvector/BM25 index. I then ran it head-to-head against three modern approaches on the same live stack, the same model (`gemini-3.5-flash-lite`) and the same questions. This report covers what I found, what the data supports, and where it does not.

**The short version.**
- Multi-hop, cross-paper questions are where graph-guided retrieval pays off. ArchGraph-RAG answered **4 of 4** three-hop cross-paper questions correctly. The three baselines got 1–2 of 4.
- Overall it scored **87.5% vs 75.0%** for each baseline.
- It costs more per query than the cheapest baseline and still fails 3 of 24 questions. Those failures are documented in Section 3.
- The benchmark is small (24 questions). Read the numbers as direction, not proof.

1. [Video & Architecture](#1-video--architecture)
2. [The numbers](#2-the-numbers)
3. [Honest failure notes](#3-honest-failure-notes)
4. [Real data & worked examples](#4-real-data--worked-examples)
5. [Engineering decisions & quickstart](#5-engineering-decisions--quickstart)

---

## 1. Video & Architecture

> 🎬 **Walkthrough video: _coming soon_** (to be recorded last)
> <!-- VIDEO: replace this block with the embedded walkthrough -->

This section describes the full retrieval flow, from question to verified `[chunk_id]` answer. It is merged from the earlier standalone reference, [docs/graph_flow_end_to_end.md](docs/graph_flow_end_to_end.md), which remains in the repo.

### 1.1 The corpus and the shared key

The corpus is **35 curated arXiv papers (2017–2026)** across five tightly coupled layers of the LLM stack, where a breakthrough in one layer creates a bottleneck or design driver in the next:

1. **Core Transformer block & residuals:** Pre-LN, RMSNorm, SwiGLU, mHC, Engram, AttnRes
2. **Attention & sparse compute:** MHA, MQA, GQA, MLA, NSA, Gemma 3, DSA, DeepSeek-V4
3. **Scaling, context & pre-training:** Kaplan, RoPE, Chinchilla, YaRN, ProLong, DeepSeek-V3, architecture scaling
4. **Post-training & RLVR reasoning:** InstructGPT/PPO, Constitutional AI/RLAIF, DPO, PRM, GRPO/R1, DAPO, GSPO, OAPL
5. **Inference systems & GPU kernels:** PagedAttention, AWQ, RadixAttention/SGLang, FlashAttention-3, EAGLE-3, FlashAttention-4

Neo4j (graph) and PostgreSQL pgvector (text + vectors) are joined by one deterministic key from [chunker.py](src/ingestion/chunker.py), with no translation tables:

```text
{paper_id}::s{section_idx:02d}::c{chunk_idx:02d}      e.g. deepseek_2024_v2::s02::c00
```

- **Graph → text:** every Neo4j relationship stores `source_chunk_ids` and `evidence_quotes`. After graph traversal picks paths, `fetch_chunks_by_ids()` pulls those exact paragraphs from PostgreSQL in one primary-key query.
- **Vector → graph:** every pgvector chunk row stores `entity_ids TEXT[]`. When vector search retrieves a chunk, its `entity_ids` become live entry seeds into Neo4j (*vector-seeded entry* and *Endpoint B* bridging, below).

**Ingestion** ([pipeline.py](src/ingestion/pipeline.py)) builds both stores paper by paper:

1. **Core-body filtering.** PDFs are converted to Markdown (`pymupdf4llm`), equations and tables are kept atomic, trailing sections (References, Acknowledgments, Appendices, etc.) are dropped, and each paper is capped at 18 core chunks (**620 chunks** across the 35 papers).
2. **Structured LLM extraction.** One chunk per call to `gemini-3.5-flash-lite` (SQLite-cached by content hash), constrained by Pydantic enums in [ontology.py](src/schema/ontology.py) (**8 entity types, 12 relation types**) plus a short verbatim `evidence_quote`.
3. **3-tier entity resolution and graph commit.** Aliases are normalized with version/precision and contrastive-sibling guards ([entity_resolver.py](src/ingestion/entity_resolver.py)), then merged into Neo4j with `MENTIONED_IN` / `IN_PAPER` links.
4. **Batched embedding and mention tagging.** One batch embedding call per paper (`gemini-embedding-001`, 768-dim). Text, HNSW vectors, `tsvector` and resolved `entity_ids` go into pgvector.

### 1.2 Runtime execution order

`GraphVectorEngine.retrieve()` runs the **vector lane first**, so its top hits can seed the graph lane. The two lanes are not independent parallel tubes.

```mermaid
flowchart TD
    Q["1. User question"] --> EL["2. Entity resolver & linker (Tier 1 / 2 / 3 + gated paper link)"]
    subgraph RoutePhase["Inside QueryRouter.route"]
        EL --> LLM["3. GeminiRouterLLM: intent, route, subqueries, template + mentioned_models"]
        LLM --> SG{"Safety, structural & slot guards"}
        SG -->|"Unindexed subject / OOS"| OOS["Refusal short-circuit (0 DB, 0 generator calls)"]
        SG -->|"Conf < 0.78, multi-clause, bridge, disconnected entities"| HYB["Upgrade VECTOR_ONLY -> HYBRID_PARALLEL"]
        SG -->|"High-confidence single lookup"| VECMODE["Keep VECTOR_ONLY"]
        HYB --> TVAL{"Validate LLM template + graph.has_entity()"}
        TVAL -->|"Valid"| TREADY["template_assigned_by = llm"]
        TVAL -->|"None / invalid"| TFALL["_select_template() / vector-seeded T6"]
    end
    TFALL --> VS{"0 concept entities or aggregating?"}
    TREADY --> VLANE
    VS -->|"Yes: borrow seeds"| VLANE
    subgraph VectorLane["4a-4d. Vector + lexical lane (runs first)"]
        VLANE["pgvector queries on vector_subquery"] --> DENSE["4a. Dense HNSW (top 20)"]
        VLANE --> BM25["4b. BM25 tsvector (top 20)"]
        DENSE --> RRF["4c. RRF (k=60) -> top 15"]
        BM25 --> RRF
        RRF --> CE["4d. Stage-2 reranker (top 3)"]
    end
    CE -.->|"0-entity / aggregation seeds"| T6SEED["Vector-seeded T6 entry"]
    CE -.->|"Endpoint B: top-2 chunk entities"| BRIDGE
    CE -.->|"Endpoint B: top-3 chunk entities"| PPR
    subgraph GraphLane["3a-3d. Cypher, bridging, PPR, selection, chunk fetch"]
        T6SEED --> GRAPHRUN["3a. Cypher template T1-T6 (Neo4j + params)"]
        GRAPHRUN --> WEAK{"Empty or missed a question entity?"}
        WEAK -->|"Yes"| T6CAS["Cascade into T6 dynamic subgraph"]
        WEAK -->|"No / after T6"| T5CHK{"Template is T5 aggregation?"}
        T6CAS --> T5CHK
        T5CHK -->|"Yes: skip bridging + PPR"| RANK
        T5CHK -->|"No"| BRIDGE["3b. Endpoint bridging (T4, 1..3 hops)"]
        BRIDGE --> PPR["3c. HippoRAG PPR (alpha=0.85)"]
        PPR --> RANK["3d. Diversity-aware top-3 path selection"]
        RANK --> CHUNKS["Per-hop chunk fetch from pgvector"]
    end
    CE --> GAP{"4.5 Evidence-gap check (turn 1 of max 2)"}
    CHUNKS --> GAP
    GAP -->|"Gap found"| PASS2["Turn 2: 1 vector search + 1 PPR expansion"]
    GAP -->|"Sufficient"| CTX
    PASS2 --> CTX
    subgraph Synthesis["5-6. Context merge & citation gate"]
        CTX["5. Normalize scores, dedupe by chunk_id (max 6 passages)"] --> GEN["6a. Generator, neutral prompt"]
        GEN --> GATE{"6b. Citation gate ladder"}
        GATE -->|"Valid"| OK["PASS"]
        GATE -->|"Invalid / uncited"| REP["Repair -> crop -> extractive fallback -> abstain"]
    end
```

### 1.3 The six execution branches

| Branch | Trigger | Graph work | Vector work | Max turn-2 loops |
|---|---|---|---|:---:|
| **1. Refusal** | Non-domain query, or a model named in the question is not in the corpus | None | Subject text check only | 0 |
| **2. `VECTOR_ONLY`** | Confidence ≥ 0.78, no structural bridge/clause signals | None | Full 4a–4d | 0–1 |
| **3. T5 corpus aggregation** | `CORPUS_AGGREGATION` intent + a mapped relation word | T5 global scan with optional anchor / year / min-sources (falls back to T6 if empty) | Always on (top_k=3) | 0–1 |
| **4. Vector-seeded T6** | Graph/hybrid route with **0** resolved concept entities | Borrows `entity_ids` from 4d → T6 + bridging + PPR | Full 4a–4d | 0–1 |
| **5. Full multi-hop (T1–T4)** | Graph/hybrid route with 1+ verified concept entities | T1–T4 (+T6 if weak) + bridging + PPR + path ranking | Full 4a–4d | 0–1 |
| **6. Vector floor** | 3b finds zero graph paths even after T6, bridging and PPR | No chunks returned | Full 4a–4d answers alone | 0–1 |

These branches are the *runtime* branches. The UI's `flow_pattern` label (1/6–6/6) is a separate tag on the response. The benchmark log shows pattern 6/6 is the refusal short-circuit. Pattern 5/6 in the original reference is "keep `VECTOR_ONLY`". I only observed patterns 1/6, 2/6, 4/6 and 6/6 in the live benchmark (Section 3).

### 1.4 Block-by-block walkthrough

#### Block 2: 3-tier entity resolver & linker
Entity resolution runs **before** the router LLM, mapping question phrases to verified Neo4j nodes (`graph.has_entity(id)`) and disambiguating same-name entities of different types (for example `arch_component::transformer` vs `model_family::transformer`).

1. **Tier 1, exact alias scan (0 API calls).** Scans the question against the normalized alias index (`"MLA"` → `arch_component::multi_head_latent_attention`), ordered by first appearance.
2. **Gated paper expansion (`T1·paper`).** Paper titles such as *"Attention Is All You Need"* link `paper::vaswani_2017_transformer`. The `paper → INTRODUCES` concept expansion fires **only when fewer than 1 concrete concept was already resolved**. Otherwise 7+ unrelated introduced concepts (Scaled Dot-Product Attention, Positional Encoding, …) would pollute the downstream Cypher templates.
3. **Tier 2, fuzzy lexical match (0 API calls).** Extracts up to 8 noun phrases and matches word overlap against entity names (`"pre normalization transformer"` → `arch_component::pre_ln`).
4. **Tier 3, semantic match (1 batched embed call).** Cosine-matches remaining phrases to entity descriptions at a strict threshold of **≥ 0.78**.
5. **Post-LLM check.** Extra entities emitted by the router LLM are also resolved before template slots are validated.

Tiers 2 and 3 are protected by guards (`has_version_conflict`, dense-vs-MoE scale, `is_contrastive_sibling`) that prevent false merges across model versions or architectural opposites.

#### Block 3: agent router & subject gate
One structured JSON call to `GeminiRouterLLM.classify()` (`gemini-3.5-flash-lite`, no heuristic fallback in live mode), then three deterministic checks.

- **Output contract (`RouterLLMOutput`):** `query_intent` (`SINGLE_FACT_DEFINITION`, `LINEAGE_MULTI_HOP`, `MODEL_OR_COMPONENT_COMPARISON`, `BOTTLENECK_TRACE`, `CORPUS_AGGREGATION`, `UNSTRUCTURED_GRAPH_EXPLORATION`, `UNSUPPORTED_DOMAIN`), `route` (`VECTOR_ONLY`, `GRAPH_ONLY`, `HYBRID_PARALLEL`, `OUT_OF_SCOPE`), `confidence`, `standalone_query`, `graph_subquery`, `vector_subquery`, `extracted_entities`, `metadata_filters`, `cypher_template_id` + `template_params`, and **`mentioned_models`** (used by the subject gate).
- **Template validation.** An LLM-assigned `(template, params)` must pass `validate_params()` and every bound `entity_id` must exist in the graph. Otherwise `_select_template()` picks a template deterministically (`template_assigned_by` = `llm` | `heuristic_fallback` | `none`).
- **Guardrails.** (1) **Subject gate** ([subject_gate.py](src/retrieval/subject_gate.py)): if any model in the LLM's `mentioned_models` list fails `vector_store.text_exists()`, the route is overridden to `OUT_OF_SCOPE`. (2) **Confidence floor** (`0.78`): lower confidence upgrades to `HYBRID_PARALLEL`. (3) **Structural upgrade:** implicit bridge cues, multi-clause questions, or entities in disconnected graph components (found with Union-Find) force `VECTOR_ONLY → HYBRID_PARALLEL`.

**Parameterized Cypher templates.** All entity IDs, filters and limits travel as Neo4j `$params`. Raw LLM output never touches Cypher syntax.

| ID | Name | Start nodes | Traversal | Hops / cap | Post-processing |
|---|---|---|---|---|---|
| **T1** | `COMPONENT_LINEAGE` | First component / technique / training-method entity, else `ids[0]` | Undirected over 9 semantic relations (excludes `INTRODUCES`, `IN_PAPER`, `MENTIONED_IN`, `CITES_INSPIRED_BY`) | 1..3, `LIMIT 50` | Ranked in 3d; cascades to T6 if empty or missing a named entity |
| **T2** | `MODEL_ARCHITECTURE_DIFF` | First 2 `model_family::*` entities | Directed outgoing over 8 relations | 1, `LIMIT 50` | Computes `shared` / `only_a` / `only_b` in Python |
| **T3** | `BOTTLENECK_SOLVERS` | First `bottleneck::*` entity, else `ids[0]` | Undirected over `MITIGATES`, `CAUSES_BOTTLENECK`, `ADOPTS_COMPONENT`, `REQUIRES`, `EXTENDS` | 1..3, `LIMIT 50` | Cascades to T6 if weak |
| **T4** | `BRIDGE_PATH_2_TO_3_HOP` | `ids[0]` ↔ `ids[-1]` | Undirected `allShortestPaths`, excluding `IN_PAPER` / `MENTIONED_IN` | 1..3, `LIMIT 50` (direct) / `LIMIT 10` (per bridging pair) | Cascades to T6 if weak |
| **T5** | `CORPUS_AGGREGATION` | Global scan by `$relation_type` (+ optional `$category`, `$min_year`); an anchor if exactly 1 non-paper entity | Directed outgoing, 1-hop global scan | limit 200 (max 500) | Python filter enforces anchor reachability and `min_sources ≥ 2`; computes counts |
| **T6** | `DYNAMIC_SUBGRAPH_FALLBACK` | All resolved non-paper entities (cap 20), or vector-chunk `entity_ids` if none resolved | Undirected, excludes `IN_PAPER` / `MENTIONED_IN` | 1..2, `LIMIT 50` | `_rerank_hops()` keeps the top 2 hops per seed, capped at `max(8, seeds × 2)` |

#### Blocks 4a–4d: vector + lexical lane (runs before 3b)
The vector channel runs on **every in-scope query**, even `GRAPH_ONLY`.

- **4a Dense:** embeds `vector_subquery` (`gemini-embedding-001`, SQLite-cached) and queries the pgvector HNSW index, top 20.
- **4b BM25:** PostgreSQL `tsvector` GIN index with `ts_rank_cd`, top 20. This catches acronyms, hyperparameters and math tokens.
- **4c RRF:** Reciprocal Rank Fusion (`rrf_k = 60`), top 15 candidates. Unweighted RRF alone suffers from cosine crowding in a uniform ML corpus, so reranking matters.
- **4d Rerank:** in live mode, `GeminiApiReranker` scores all 15 passages jointly in **one batched JSON call** and returns the top 3. (Offline CI uses a deterministic `TokenInteractionReranker` that weights the `[Paper: Title]` segment at 0.20× so a title like "Attention Is All You Need" cannot flood the top 3.)

**Cross-lane output (4d → 3b):** the top-2 chunks' stored `entity_ids` become **Endpoint B** for bridging, and the top-3 chunks' entities are used for PPR.

#### Block 3b: graph traversal, bridging, PPR and path ranking
For every template except T5, three complementary signals are merged into one path pool.

**3b-i. Primary template + T6 cascade.** The selected template runs with `limit = 50`. T1–T4 execute a single query (T1 starts from one root; T4 bridges only `ids[0]` ↔ `ids[-1]`), so `_is_weak()` checks whether paths are empty or fail to cover any resolved non-paper entity. If so, T6 runs over all resolved seeds.

**3b-ii. Goal-directed endpoint bridging.** T1–T4 only traverse between entities the user *named*. If the question implies an unnamed target (for example, "…which DeepSeek model was trained with GRPO without SFT?", never naming DeepSeek-R1-Zero), vector search's Endpoint B acts as a destination pin.

- Example: question entities **A = [A, B, C]**, top-2 vector chunks carry **[A, D, E]**. `A` overlaps and is removed from Endpoint B, leaving **B = [D, E]**. Bridging runs T4 on 3 × 2 = 6 pairs.
- Hard cap: `endpoints_a[:3] × endpoints_b[:4]` = at most **12 pairs**. Path signatures already found in 3b-i are deduplicated.
- If a pair is unreachable within 3 hops, T4 returns zero paths without failing. Longer links are picked up by PPR.

**3b-iii. HippoRAG personalized PageRank** ([ppr.py](src/retrieval/ppr.py)). PPR is a single sparse linear-algebra pass (`nx.pagerank`, about 2 ms in memory, cached while node/edge counts match). It is not a backtracking search.

- **Edge weights:** `IN_PAPER` and `MENTIONED_IN` = 0 (excluded; otherwise any two concepts in one paper look 2 hops apart). `INTRODUCES` = 0.35 (damps paper-hub shortcuts). The other 10 architectural edges = 1.0 forward, 0.75 reverse.
- **Personalization (`alpha = 0.85`):** all Endpoint A concepts seeded at 1.0, all Endpoint B concepts (from the top-3 vector chunks, excluding A) at 0.6. Each step passes 85% of a node's rank along weighted edges and teleports 15% back to the seeds.
- **Why it works:** a node that sits between both endpoints (such as MLA between DeepSeek-V3 and the KV cache) receives mass from both sides and spikes. Large hubs lose mass to 1/N fan-out and the 0.35 damper. Dead ends decay toward zero.
- **Path extraction:** takes the top 12 active nodes plus seeds, scores each edge `(u, rel, v)` by `weight × sqrt(score(u) × score(v))`, forms 1- and 2-hop bridge candidates (1.25× bonus when a 2-hop path links an Endpoint A node to an Endpoint B node, 1.15× when both ends are seeds), and merges the top **5** unique paths.

*Design note: Louvain community summaries were deliberately excluded. Multi-document summaries blur exact formulas, precision qualifiers (FP8 vs BF16) and per-hop `[chunk_id]` provenance. PPR plus T5 provide global reach at the triple level instead.*

**Funnel for a large query (4 user entities + 5 vector entities):**

| Stage in 3b | Mechanics and hard cap | Ceiling | Typical unique paths | Max hops |
|---|---|:---:|:---:|:---:|
| Primary template | 1 Cypher query (T1–T4, `LIMIT 50`) | 50 | 5–20 | 3 |
| Weak T6 cascade | Only if weak; `max(8, 4 seeds × 2)` | 8 | 0–8 | 1 |
| Endpoint bridging | 3 × 4 = 12 pairs × `LIMIT 10` | 120 | 2–15 | 3 |
| HippoRAG PPR | 1 pass over 9 seeds (`top_k = 5`, `max_hops = 2`) | 5 | 1–5 | 2 |
| **Combined pool (deduped)** | Merged by exact edge-sequence signature | 183 | **15–45** | **1–3** |

**3d. Path verbalizer, top-3 selection and per-hop chunk fetch.**

- Each hop is verbalized as `"{source} {relation} {target}. {evidence_quotes}"`. Because evidence quotes are short, ranking 15–45 paths takes about 1–7 ms on CPU with zero LLM calls.
- Path score: `raw_score(query, path) − 0.25 × max(one_hop_scores) × (len(path) − 1)`. The top 15 form the pool.
- Greedy diversity-aware selection picks up to 3 paths maximizing `norm_base_score + 0.25 × uncovered_entity_ratio + 0.15 × uncovered_clause_term_ratio − 0.30 × max_edge_jaccard − 0.20 × max_chunk_jaccard`.
- The top 3 paths' `source_chunk_ids` are fetched from PostgreSQL in one batch. The best-proving chunk per distinct hop is selected (scored against `question + verbalized hop`), then backfilled up to `graph_top_k = 3`.

#### Step 4.5: bounded 2-turn evidence-gap refinement
Before assembling context, `EvidenceGapRefiner` ([evidence_gap.py](src/retrieval/evidence_gap.py)) checks pass-1 evidence. It is hard-capped at `HARD_MAX_TURNS = 2`, meaning at most one pass-2 loop and none for refusals. Four gap triggers:

1. **Missing symbol/equation:** verbatim math tokens or an "equation"/"formula" ask absent from pass-1 chunks.
2. **Missing explicit entity:** an entity named in the question never appears in pass-1 text or `entity_ids`.
3. **Unexplored bridge:** a cue such as "predecessor" or "distilled" plus a model mentioned only in passing whose spec was not retrieved.
4. **Missing clause / quantitative ask:** a compound sub-clause or a "how many/much/long" question lacks coverage.

If a gap is found, pass 2 runs **one focused hybrid search** on a synthesized `gap_query` (excluding pass-1 IDs) **plus one PPR pass** seeded with the gap entities, then merges new supporting chunks.

#### Block 5: score-deduplicated context
- Vector scores (already in [0,1]) and graph scores (min-max normalized) are put on one scale.
- Chunks are merged by `chunk_id`. A chunk found by **both** lanes gets only a `+0.05` corroboration bonus, so dual retrieval breaks ties but never beats a clearly higher-scoring chunk. No biasing "high-priority" badges are emitted.
- Up to **6 passages** are assembled with graph facts first (`=== GRAPH-DERIVED FACTS & LINEAGE PATHS ===`, direction-aware verbalization, per-hop quoted evidence, `Corpus aggregate:` bullets, each with inline `[chunk_id]`), then `=== RETRIEVED TEXT PASSAGES ===`.
- The citation whitelist (`allowed_chunk_ids`) is the union of the passage IDs, graph-fact IDs and template source IDs.

#### Block 6: generator and the citation gate ladder
1. **Instant gatekeeper.** If the router or the synthesizer's re-check of unverified subjects triggers `OUT_OF_SCOPE`, it refuses immediately with zero generator calls. If `allowed_chunk_ids` is empty, it abstains (`INSUFFICIENT_TEXT`).
2. **Generation.** `GeminiGeneratorLLM` must cite `[chunk_id]` on each substantive claim and may give honest partial answers with explicit caveats.
3. **Gate ladder** (`generate → validate → repair → crop → fallback → deliver`):
   - **validate:** no invented IDs, every cited ID resolves in PostgreSQL, no uncited claims.
   - **repair** (max 1): feeds the exact sentence errors plus the allowed IDs back to Gemini.
   - **crop:** drops only the offending sentences if at least one valid claim survives.
   - **fallback:** if none survive, builds a safe extractive answer from cited graph facts plus the top passage sentence.
   - **deliver:** emits `PASS`, `REPAIRED_PASS`, `CROPPED` or `EXTRACTIVE_FALLBACK`, or `Abstained` / `Refused`.

### 1.5 Worked retrieval traces

**Trace 1: compound question, endpoint bridging and PPR.**
*"Which bottleneck connects PPO and GRPO, and which DeepSeek model was trained with GRPO without supervised fine-tuning?"*

1. The router classifies `LINEAGE_MULTI_HOP` / `HYBRID_PARALLEL` (confidence 0.91) and splits graph and vector subqueries. Tier-1 links `training_method::ppo` and `training_method::grpo` ("DeepSeek" alone is intentionally not guessed). "connects" plus 2 entities selects **T4**.
2. The vector lane runs first and returns `deepseek_2025_r1::s02::c00`, tagged with `model_family::deepseek_r1_zero`, `training_method::grpo` and `bottleneck::critic_model_memory_overhead`.
3. `T4(ppo, grpo)` finds `PPO -[CAUSES_BOTTLENECK]-> Critic Model Memory Overhead <-[MITIGATES]- GRPO`. Endpoint bridging then fires `T4(grpo ↔ deepseek_r1_zero)` and pulls the edge to **DeepSeek-R1-Zero** even though "R1-Zero" was never typed. PPR reinforces both from either end.
4. Stratified chunks cover the PPO critic overhead, GRPO critic removal and R1-Zero pure RL. The gate returns `PASS`.

(This is the same question as benchmark item L13. In the live benchmark ArchGraph still missed the "critic / value model" concept on it. See Section 3. This trace is the design intent from the original reference, not a record of that run.)

**Trace 2: paper-title linking, contrastive guards and title down-weighting.**
*"How did the post-norm layer of Attention Is All You Need evolve into the pre-norm layer and LLaMA's Pre-RMSNorm, and why did Post-LN need a learning-rate warm-up?"*

- Tiers 1/2 resolve `post_ln`, `pre_ln`, `llama_1` and `pre_rmsnorm`. The contrastive-sibling guard stops "pre-norm" blurring into "post-norm". Because concrete concepts are already resolved, `INTRODUCES` expansion is gated off.
- Weighting the `[Paper: Attention Is All You Need]` segment at 1.0× let the 2017 Transformer paper flood the top-3 vector chunks, even though the warm-up explanation is in Xiong et al. (2020), `xiong_2020_preln::s01::c00`. Down-weighting the title to 0.20× lets the Pre-LN gradient chunk win.
- Graph chain: `Transformer -[ADOPTS_COMPONENT]-> Post-LN <-[REPLACES_IN]- Pre-LN <-[EXTENDS]- Pre-RMSNorm <-[ADOPTS_COMPONENT]- LLaMA-1`.

**Trace 3: zero entities resolved, vector-seeded T6 and the turn-2 gap loop.**
*"The rotary extension method that needs 10x fewer tokens improves on which interpolation approach, which model family did it stretch to 128k tokens, and does it alter the architecture?"*

- No concept is named, so 0 entities resolve. `search_hybrid_reranked(top_k=2)` returns `peng_2023_yarn` chunks tagged `yarn`, `position_interpolation` and `llama_2`. These seed T6 (`vector_seeded=True`).
- Pass 1 covers YaRN, "10x fewer tokens" and Position Interpolation but misses the final yes/no clause. The gap refiner builds `gap_query="yarn alter architecture"`, runs turn 2, and pulls `peng_2023_yarn::s04::c00`, which states YaRN requires no architecture change (`turns_used = 2`).

**Guardrail traces.**
- *Unindexed subject:* "What context length does Gemini 1.5 Pro support, and which attention variant does it use?" The subject check finds "Gemini 1.5" is not in the indexed text, so the router refuses with 0 Neo4j hops, 0 vector calls and 0 generator calls.
- *False-premise caveat:* "How many KV heads does LLaMA-1 use in its GQA layers?" The router may guess `VECTOR_ONLY`, but Union-Find finds `llama_1` and `gqa` have no direct edge (2 disconnected groups), so the structural upgrade forces `HYBRID_PARALLEL` and surfaces the paper stating LLaMA uses standard MHA.

*The original reference also contains an offline 60-question ablation table. Its figures differ from the frozen-set figures in Section 2.2, so they are not duplicated here.*

---

## 2. The numbers

### Setup

I compared four systems on 96 live queries (4 systems × 24 questions). The questions are split evenly across six types (4 each): single-hop, two-hop, three-hop cross-paper, implicit bridge, aggregation/caveat, and out-of-scope. A question passes only if it is not refused, every citation is valid, and the answer covers **all** required concepts. Out-of-scope questions pass only on abstention.

| System | What it is |
|---|---|
| **Hybrid Vector RAG** | Dense + BM25 → RRF → Gemini reranker, top 6 |
| **HippoRAG 2** | Entity + passage graph, personalized PageRank, LLM triple filter |
| **ReAct graph agent** | An LLM loop (up to 5 steps) with vector, neighbor, path and aggregate tools |
| **ArchGraph-RAG** | This project |

Everything ran on `gemini-3.5-flash-lite`. Data: [live_35p_results.json](data/benchmark/live_35p_results.json). Questions: [live_35p_eval_24.json](data/benchmark/live_35p_eval_24.json).

### Finding 1: the gap is multi-hop, and it is specific

On single-hop and two-hop questions all four systems are effectively tied. Hybrid RAG is already strong at 100% there, so the graph adds nothing on easy questions. The separation appears on **three-hop cross-paper** questions: ArchGraph-RAG scored 100%, Hybrid 50%, ReAct 50%, HippoRAG 2 25%. That single stratum is the whole 12.5-point overall gap (3 questions out of 24).

Everything else is a tie or near-tie. Implicit-bridge questions are 75% for every system. Aggregation is the weak spot for all of them (25–50%).

### Finding 2: ArchGraph retrieves the right papers more often

| System | Strict | Concept recall | Evidence-paper recall@6 | Context precision |
|---|---:|---:|---:|---:|
| Hybrid k=6 | 75.0 | 77.1 | 77.5 | 81.7 |
| HippoRAG 2 | 75.0 | 79.6 | 79.2 | 82.5 |
| ReAct | 75.0 | 79.6 | 86.2 | **86.3** |
| **ArchGraph-RAG** | **87.5** | **87.5** | **95.8** | 82.2 |

ArchGraph put a required paper in its six passages 95.8% of the time, against 77–86% for the others. That is consistent with the accuracy result. Better evidence recall leads to more complete multi-hop answers. It does not lead on precision: ReAct's context is cleaner (86.3 vs 82.2).

### Finding 3: it is not the cheapest, and ReAct is the most expensive

| System | LLM calls (avg) | Tokens (avg) | p50 active latency | Projected $/1K queries |
|---|---:|---:|---:|---:|
| Hybrid k=6 | 2.08 | 4,850 | 13.00 s | 6.85 |
| HippoRAG 2 | 2.08 | **3,840** | **3.56 s** | **6.34** |
| ReAct | 5.96 (max 11) | 8,607 | 12.28 s | 7.00 |
| **ArchGraph-RAG** | 3.08 (max 4) | 7,020 | 7.40 s | 7.68 |

ArchGraph sits between the fixed-pipeline systems and the free-form agent. It averaged 3.08 LLM calls with a hard cap of 4, while ReAct averaged 5.96 and reached 11 on a single-hop question. HippoRAG 2 is clearly the cheapest and fastest. ArchGraph's projected cost is the highest of the four.

Caveats: *active* latency excludes time the rate limiter spent sleeping (free tier, 13 requests per minute), so it is not production latency. Dollar figures are projections from measured tokens at the assumed rates in `.env`, not billed amounts.

### Finding 4: safety behavior differs even when the score is the same

All four systems pass 100% of the out-of-scope questions. But only ArchGraph does it with a **hard refusal** (pattern 6/6, 1 LLM call, about 1.5K tokens). The others abstain in generated text after running full retrieval. ArchGraph also had the lowest false-refusal rate (10.0% vs 15.0% for the others). Citation validity was 100% for every system.

One metric went against ArchGraph: the claim-faithfulness judge scored ArchGraph lowest (43.9 vs 50.6–54.9). That judge scored a correct, fully cited one-line answer (L01) at 0.0, so I treat it as noisy. I report it rather than hide it, and I do not have an explanation for the ordering.

### Where each question landed

Per-question results (see Section 3 for the individual failures). Failures are scattered rather than shared, which is why overall scores tie at 75%. Hybrid and HippoRAG 2 fail on the three-hop block. ReAct fails on a single-hop question (L03) and one three-hop question (L11). ArchGraph's only failures are L13, L17 and L19, discussed next.

### Supporting evidence from the earlier offline ablation

An earlier offline setup (12 synthetic papers, mock embedder, rule-based router) is **not comparable** to the numbers above. In it, ArchGraph scored 81.7% vs 63.3% for tuned hybrid RAG (p = 0.003) on a 60-question set, and 75.0% vs 25.0% on aggregation. That set was later used for development. On a 16-question held-out set the result was 81.2% vs 75.0%. When hybrid RAG was given the same passage budget (`top_k=6`), it reached 83.3% overall. Much of the multi-hop lead there was budget, and what survived was aggregation. The live benchmark gives hybrid the same k=6 budget and the three-hop gap still appears.

---

## 3. Honest failure notes

ArchGraph failed three questions. Two of them every system failed.

| Question | Who failed | What happened |
|---|---|---|
| **L13** Which bottleneck connects PPO and GRPO, and which DeepSeek model was trained purely with GRPO? | All four | ArchGraph named DeepSeek-R1-Zero correctly but said the context did not mention a bottleneck, missing the "critic / value model" concept (recall 0.5). |
| **L17 (Q058)** Which architectural components show up in more than one model family? | Hybrid, HippoRAG 2, **ArchGraph** | ArchGraph routed to the T5 aggregation template (pattern 4/6) and answered "not enough evidence". **ReAct got this one right**, listing DeepSeekMoE and other shared components. This is a real competitor win on the question type the graph should be best at. |
| **L19 (Q082)** How many KV heads does Post-LN use in its Grouped-Query Attention layers? (false premise) | All four | The right answer corrects the premise (Post-LN is a normalization scheme). ArchGraph refused with "not enough evidence" instead. |

Other things the data shows:

- **ArchGraph does not win everywhere.** It ties on implicit bridges, trails ReAct on context precision, trails HippoRAG 2 on cost and latency, and ties the field on aggregation.
- **The baselines fail in different places.** On L10 (three-hop) Hybrid and HippoRAG 2 missed all three concept groups. On L12 Hybrid, HippoRAG 2 and ReAct each missed one.
- **Pattern coverage was uneven.** ArchGraph's 24 queries landed on patterns 1/6 (12), 2/6 (7), 6/6 (4) and 4/6 (1). Patterns 3/6 and 5/6 were never exercised.
- **Sample size.** Each question type has 4 questions, so one question moves a type by 25 points. I did not run a significance test on this benchmark.
- **Possible bias.** The benchmark questions were written by me, the same person who built ArchGraph, and the competitor baselines are my own re-implementations, not the original authors' code.
- **Earlier offline failure modes still apply:** facts that exist only in text never reach the passage budget, bridge entities described but not named, and caveat chunks ranked below topical ones.

---

## 4. Real data & worked examples

**Live corpus:** 35 papers (2017–2026), 620 chunks in pgvector, 809 entities in Neo4j. HippoRAG 2's graph had 1,429 nodes and 559 unique semantic triples. All examples below are copied from [live_35p_results.json](data/benchmark/live_35p_results.json) (ArchGraph, `gemini-3.5-flash-lite`).

**Pattern 1/6, single-hop (L01).** *"What is the exact scaled dot-product attention equation introduced in Attention Is All You Need?"* Route `HYBRID_PARALLEL`, template `T6_DYNAMIC_SUBGRAPH_FALLBACK`. Answer: Attention(Q,K,V) = softmax(QKᵀ/√d_k)V, cited to `vaswani_2017_transformer::s09::c00`. Cost: 5.46 s, 3 LLM calls, 6,006 tokens.

**Pattern 2/6, two-hop lineage (L05).** *"How did LayerNorm evolve into Pre-LN and RMSNorm, and which stabilization problem did Pre-LN solve without a warm-up?"* Template `T1_COMPONENT_LINEAGE`. The answer cites both the Pre-LN paper (`xiong_2020_preln`) and the RMSNorm paper (`zhang_2019_rmsnorm`), which is the cross-paper link a single retrieval often misses. Cost: 7.61 s, 4 calls, 8,705 tokens.

**Pattern 6/6, refusal (L21).** *"Describe the exact speculative decoding tree width and RLVR critic loss inside OpenAI o1 / o3."* Answer: "The indexed corpus does not cover OpenAI o3, so I can't answer this without guessing." Cost: 2.43 s, 1 call, 1,529 tokens, no retrieval answer generated.

**Pattern 4/6, aggregation (L17), a failure.** The T5 corpus-aggregation template was selected but the answer was "The retrieved context does not contain enough evidence to answer this question." See Section 3.

**Guarded coreference.** Follow-up handling is opt-in: the frontend sends chat history only when a message looks like a follow-up. In one live check, "How does FlashAttention-4 improve on it?" after a FlashAttention-3 turn was rewritten and linked both papers (pattern 1/6). Standalone queries pay no extra cost.

---

## 5. Engineering decisions & quickstart

| Decision | Chose | Over | Why |
|---|---|---|---|
| Multi-hop strategy | Bounded Cypher templates + PPR + max-2-turn loop | Free-form ReAct loop | 3.08 avg calls (max 4) vs 5.96 (max 11) and higher strict accuracy here. ReAct won L17 and context precision. |
| Subject gate | LLM-extracted `mentioned_models` checked against the corpus | Regex model-name rules | Regex needed a new caveat for each question set. An earlier regex fix cut false refusals on Q1–Q91 from 12 to 0, then the LLM list replaced it. |
| Vector round trips | One SQL CTE (`funnel_trace`) | Separate dense / BM25 / RRF queries | Removed 4 redundant DB calls per query. |
| Second-pass reranker | `GeminiApiReranker` | Local ONNX or token-interaction rerankers | In earlier tests the local reranker was slower (~2.7 s vs ~1.1 s) and the token-interaction one (~90 ms) missed evidence on Q18 and Q71. |
| Coreference | Opt-in, frontend-gated | Always rewrite | Zero overhead for standalone queries. |
| Citation gate | Ladder: validate, repair, crop, extractive fallback, deliver or abstain | Trust the generator | 100% valid citations across all four systems. |
| Dropped competitor | LightRAG | Including it | Its retrieval is 1-hop dual-level, so I judged it not competitive on multi-hop and did not run it. |

### Quickstart & reproducibility

```powershell
docker compose up -d neo4j postgres          # Postgres is mapped to host port 5433
# .env: GEMINI_API_KEY=...  (see .env.example)
.\.venv\Scripts\python.exe scripts/ingest_phase1.py --dry-run-budget
.\.venv\Scripts\python.exe scripts/ingest_phase1.py --seed-only --index-vectors --max-budget-usd 1.00
$env:RAG_MODE="live"; .\.venv\Scripts\python.exe -m uvicorn src.api.main:app

# Live 4-way benchmark (about 27 minutes on the free tier)
$env:PYTHONPATH=(Get-Location).Path
.\.venv\Scripts\python.exe -u scripts/benchmark_live_4way.py --no-resume
.\.venv\Scripts\python.exe scripts/benchmark_live_4way.py --summarize-only

# Earlier offline benchmark and tests
.\.venv\Scripts\python.exe scripts/benchmark_phase5.py
.\.venv\Scripts\python.exe -m pytest -q
```

| What | File |
|---|---|
| Live benchmark runner | [scripts/benchmark_live_4way.py](scripts/benchmark_live_4way.py) |
| Competitor baselines | [src/evaluation/competitor_baselines.py](src/evaluation/competitor_baselines.py) |
| Subject gate | [src/retrieval/subject_gate.py](src/retrieval/subject_gate.py) |
| Router / flow patterns | [src/retrieval/router.py](src/retrieval/router.py) |
| Graph retrieval flow | [docs/graph_flow_end_to_end.md](docs/graph_flow_end_to_end.md) |

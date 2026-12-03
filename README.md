# ArchGraph-RAG

Graph-guided retrieval-augmented generation over 35 LLM-architecture papers (2017–2026). A Neo4j knowledge graph and a pgvector/BM25 index share one chunk key, so every graph hop can be traced to the paragraph it came from. Every claim in a generated answer must cite a `[chunk_id]` that passes a citation gate.

> **Walkthrough video: coming soon.**
> <!-- VIDEO: replace this block with the embedded walkthrough -->

![Answer to a three-hop question with a citation preview open](docs/figures/l10_answer_cite.png)
*Live answer to benchmark question L10, a four-paper alignment chain. Each grey tag is a cited chunk. Clicking a tag opens the source paragraph, shown here for `ouyang_2022_instructgpt::s02::c02`.*

**Preliminary results** (24 questions, 4 systems, all on `gemini-3.5-flash-lite`):
- ArchGraph-RAG passed 21 of 24 questions (87.5%). Hybrid RAG, HippoRAG 2 and a ReAct graph agent each passed 18 (75.0%).
- With n = 24, the difference is not statistically significant: the exact McNemar test gives p = 0.25 against Hybrid RAG and HippoRAG 2, and p = 0.375 against ReAct.
- The largest gap is on three-hop cross-paper questions, where ArchGraph-RAG passed 4 of 4 and the baselines passed 1–2.
- It has the highest projected cost per query of the four systems.

**Contents:** [How it works](#how-it-works) · [Corpus and knowledge graph](#corpus-and-knowledge-graph) · [Benchmark](#benchmark-preliminary) · [Failure analysis](#failure-analysis) · [Limitations](#limitations) · [Future work](#future-work) · [Quickstart](#quickstart) · [Repository layout](#repository-layout)

---

## How it works

Every query runs through six stages. The UI's flow view shows each stage live. The captures below are from L10, a pattern 2/6 run that used every stage of the graph lane, including the turn-2 gap pass. [docs/architecture.md](docs/architecture.md) has the full stage reference, the Cypher templates and every tuned parameter.

**1–3. Resolve and route.** Entities in the question are linked to graph nodes in three tiers: exact aliases, fuzzy lexical match, then embedding similarity. One structured LLM call then picks the intent, the route and a parameterized Cypher template. A subject gate refuses questions about models that are not in the corpus before any retrieval runs.

![Stages 1–3: query, entity resolver, router](docs/figures/l10_flow_1_query_router.png)

**3a–3d and 4a–4d. Two lanes that feed each other.** The vector lane (dense + BM25 → RRF → LLM reranker) runs first. Entities on its top chunks then seed the graph lane as *Endpoint B*, which finds bridge paths to targets the question never names, and *Seed B* for HippoRAG-style personalized PageRank. Candidate paths are ranked for diversity, and the chunks behind each selected hop are fetched by key.

![Stages 3a–3d and 4a–4d: graph lane and vector lane](docs/figures/l10_flow_2_lanes.png)

**4.5–5. Gap check and context merge.** If pass 1 misses an entity, equation, bridge or sub-clause from the question, the system runs one more focused search plus one PPR pass, and never more. Results are then deduplicated by `chunk_id` into at most 6 passages.

![Stages 4.5–5: evidence-gap gate, turn 2, context merge](docs/figures/l10_flow_3_gap_context.png)

**6. Generate and verify.** The generator must cite a chunk for every claim. A gate checks every citation against PostgreSQL. Failing answers are repaired once, then cropped to their valid sentences, and finally replaced by an extractive answer if nothing valid remains.

![Stage 6: generator and citation gate](docs/figures/l10_flow_4_generator.png)

The graph panel shows the search subgraph for the same query: seeds in green, selected hops in cyan, and rejected neighbors dashed.

![Search subgraph for L10](docs/figures/l10_graph.png)

Each response is tagged with one of six flow patterns: 1/6 direct hybrid, 2/6 hybrid with a turn-2 gap pass, 3/6 vector-seeded T6, 4/6 T5 aggregation, 5/6 vector-only, and 6/6 refusal. Captures of patterns 1, 2, 4, 5 and 6 are in [docs/figures](docs/figures/). See [architecture § 3](docs/architecture.md#3-runtime-overview-and-flow-patterns) for the conditions behind each pattern.

## Corpus and knowledge graph

| | |
|---|---|
| Papers | 35 arXiv papers in five layers: Transformer block (7), attention and sparse compute (7), scaling and context (7), post-training and RLVR (8), inference systems and kernels (6). Listed in [corpus_35_papers.yaml](data/manifest/corpus_35_papers.yaml). |
| Text index | 620 chunks in pgvector, at most 18 core-body chunks per paper (references and appendices dropped), 768-dim `gemini-embedding-001` |
| Graph | 809 entities across 8 types, 559 semantic edges across 12 relation types, plus provenance links to chunks and papers |
| Extraction | One `gemini-3.5-flash-lite` call per chunk, constrained to the [ontology](src/schema/ontology.py) enums, with a verbatim evidence quote required on every triple |
| Shared key | `{paper_id}::s{section:02d}::c{chunk:02d}`, stored on every graph edge (`source_chunk_ids`) and every chunk row (`entity_ids`) |

The graph is sparse. Half of the semantic edges are `EVALUATED_ON` or `INTRODUCES`, and the lineage relations are rare (`EXTENDS` has 12 edges, `REPLACES_IN` has 3). This is why the vector lane runs on every query and feeds the graph lane.

## Benchmark (preliminary)

> This benchmark is small and was written by the same author as the system. Treat it as a first signal. A larger, independently built benchmark is planned (see [Future work](#future-work)).

### Setup

Four systems answered the same 24 questions on the same live stack (Neo4j + pgvector + `gemini-3.5-flash-lite`), for 96 queries in total. The questions were drawn from the 106-question [question_bank.md](data/benchmark/legacy/question_bank.md), four in each of six types: single-hop, two-hop, three-hop cross-paper, implicit bridge, aggregation/caveat, and out-of-scope.

| System | What it is |
|---|---|
| **Hybrid Vector RAG** | Dense + BM25 → RRF → Gemini reranker, top 6 |
| **HippoRAG 2** | Entity + passage graph, personalized PageRank, LLM triple filter |
| **ReAct graph agent** | An LLM loop (up to 5 steps) with vector, neighbor, path and aggregate tools |
| **ArchGraph-RAG** | This project |

The three baselines are re-implementations in [competitor_baselines.py](src/evaluation/competitor_baselines.py), not the original authors' code. Hybrid RAG gets the same 6-passage budget as ArchGraph-RAG.

**Metrics** ([live_4way.py](scripts/benchmark/live_4way.py) and [live_eval.py](src/evaluation/live_eval.py)):

| Metric | Definition |
|---|---|
| Strict | Answerable question: not refused, citation gate valid, and every required concept group present in the answer. Each group is a list of accepted phrasings, matched lexically, with citation IDs stripped. Out-of-scope question: passes only if the system declines. |
| Concept recall | Fraction of a question's concept groups present in the answer |
| Evidence-paper recall@6 | Fraction of the question's required papers that appear anywhere in the retrieved context |
| Context precision | Fraction of final passages that come from a required paper |
| Faithfulness | LLM judge of claim support against the cited chunks. Treated as noisy (see Finding 4). |
| Cost | Projected from measured tokens at the rates in `.env`, not from billed amounts. Latency excludes time spent sleeping in the free-tier rate limiter. |

Raw results: [live_35p_results.json](data/benchmark/legacy/live_35p_results.json). Questions and gold concept groups: [live_35p_eval_24.json](data/benchmark/legacy/live_35p_eval_24.json). Paired statistics: [bench_stats.json](docs/figures/bench_stats.json).

### Results by question type

![Strict pass rate by question type](docs/figures/bench_strata.png)

![Per-question pass/fail for all four systems](docs/figures/bench_per_question.png)

All four systems are close to 100% on single-hop, two-hop and out-of-scope questions. On single-hop, ReAct's one miss (L03) is the only failure. Implicit bridges score 75% for every system, and every system fails L13. Aggregation is weak everywhere (25–50%).

The systems differ most on **three-hop cross-paper** questions: ArchGraph-RAG 100%, Hybrid RAG 50%, ReAct 50%, HippoRAG 2 25%. The paired view shows which questions account for the overall gap:

| vs ArchGraph-RAG | Only ArchGraph-RAG passed | Only the baseline passed | Exact McNemar p |
|---|---|---|:---:|
| Hybrid RAG | L10, L12 (three-hop), L18 (aggregation) | none | 0.25 |
| HippoRAG 2 | L09, L10, L12 (three-hop) | none | 0.25 |
| ReAct agent | L03 (single-hop), L11, L12 (three-hop), L18 (aggregation) | L17 (aggregation) | 0.375 |

### Retrieval quality

| System | Strict | Concept recall | Evidence-paper recall@6 | Context precision |
|---|---:|---:|---:|---:|
| Hybrid k=6 | 75.0 | 77.1 | 77.5 | 81.7 |
| HippoRAG 2 | 75.0 | 79.6 | 79.2 | 82.5 |
| ReAct | 75.0 | 79.6 | 86.2 | **86.3** |
| **ArchGraph-RAG** | **87.5** | **87.5** | **95.8** | 82.2 |

ArchGraph-RAG retrieved 95.8% of required papers, against 77–86% for the baselines. Its passages are not cleaner, though: ReAct has the highest context precision (86.3 vs 82.2). Higher evidence-paper recall goes with more complete multi-hop answers in this run.

### Cost and latency

| System | LLM calls (avg) | Tokens (avg) | p50 active latency | Projected $/1K queries |
|---|---:|---:|---:|---:|
| Hybrid k=6 | 2.08 | 4,850 | 13.00 s | 6.85 |
| HippoRAG 2 | 2.08 | **3,840** | **3.56 s** | **6.34** |
| ReAct | 5.96 (max 11) | 8,607 | 12.28 s | 7.00 |
| **ArchGraph-RAG** | 3.08 (max 4) | 7,020 | 7.40 s | 7.68 |

![Accuracy vs projected cost with Wilson 95% intervals](docs/figures/bench_cost_accuracy.png)

ArchGraph-RAG's calls are capped at 4 per query. ReAct averages 5.96 and used 11 on one single-hop question. HippoRAG 2 is the cheapest and fastest system. ArchGraph-RAG costs the most per query, about 21% more than HippoRAG 2. The 95% intervals overlap for all four systems.

### Refusals and citations

All four systems passed every out-of-scope question. Only ArchGraph-RAG refuses before retrieval (pattern 6/6: 1 LLM call, about 1.5K tokens). The baselines run full retrieval first and then decline in the generated text. ArchGraph-RAG wrongly declined 10.0% of answerable questions, against 15.0% for each baseline. Citation validity was 100% for every system.

The faithfulness judge ranked ArchGraph-RAG lowest (43.9 vs 50.6–54.9), but the judge is not reliable: it scored a correct, fully cited one-line answer (L01) at 0.0. That metric needs calibration against human labels before it can support a conclusion.

## Failure analysis

ArchGraph-RAG failed three questions:

| Question | Also failed | Stage that failed | What happened |
|---|---|---|---|
| **L13** Which bottleneck connects PPO and GRPO, and which DeepSeek model was trained purely with GRPO? | All baselines | Generation | Named DeepSeek-R1-Zero correctly but stated that the context did not mention a bottleneck, missing the critic / value-model concept (concept recall 0.5) |
| **L17** Which architectural components show up in more than one model family? | Hybrid, HippoRAG 2 | Graph (T5) | Routed to T5 aggregation (pattern 4/6), which skips bridging and PPR, and answered "not enough evidence". ReAct answered correctly by listing DeepSeekMoE and other shared components. With 74 `ADOPTS_COMPONENT` edges across 97 model families, the `min_sources ≥ 2` filter has little to aggregate. |
| **L19** How many KV heads does Post-LN use in its GQA layers? (false premise) | All baselines | Generation | The correct answer rejects the premise, since Post-LN is a normalization placement. ArchGraph-RAG abstained instead. |

![L17 aggregation flow](docs/figures/l17_flow.png)
*L17 re-run: the T5 template short-circuits the graph lane. Bridging and PPR are dimmed.*

**Run-to-run variance.** The router's template choice is not deterministic. Over three live captures of L10, it picked `T1_COMPONENT_LINEAGE` twice and `T3_BOTTLENECK_SOLVERS` once. The T3 run gave the most complete answer and is the one shown in the figures. The benchmark run used T1 and also passed. The T1 captures hedged more, opening with "the retrieved passages do not contain enough evidence to fully trace…". The benchmark was run once per system, so this variance is not reflected in the tables.

## Limitations

- **Sample size.** Each question type has 4 questions, so one question moves a type's score by 25 points. The overall 95% Wilson intervals are 69–96% for ArchGraph-RAG and 55–88% for each baseline.
- **Author bias.** The questions, gold concept groups and baseline implementations were all written by the author of the system under test.
- **Single run.** Each system answered each question once. Router and generator nondeterminism are not measured.
- **Lexical grading.** Strict pass and concept recall match accepted phrasings. A correct answer that uses unlisted wording fails, and a wrong answer that contains the listed phrases passes.
- **Extraction quality not measured.** No sample of graph triples has been hand-checked, so the precision of the knowledge graph is unknown.
- **No ablation.** The contribution of each component (bridging, PPR, gap loop, reranker) and of the hand-tuned parameters has not been measured.
- **One domain, one model.** All results are on 35 LLM-architecture papers with `gemini-3.5-flash-lite` as router, reranker and generator.
- **Unexercised paths.** Flow patterns 3/6 (vector-seeded T6) and 5/6 (vector-only) never occurred in the benchmark.

An earlier offline setup (12 synthetic papers, mock embedder, rule-based router) is not comparable to these numbers. There, ArchGraph-RAG scored 81.7% vs 63.3% for tuned hybrid RAG on 60 questions that were later used for development. On a 16-question held-out set it scored 81.2% vs 75.0%. When hybrid RAG was given the same `top_k = 6` passage budget, it reached 83.3% on the 60-question set, so most of the multi-hop lead in that setup came from the passage budget. The live benchmark gives every system the same 6-passage budget.

## Future work

The next benchmark is planned to address the limitations above:

- **Size and splits.** Grow to about 250 questions: a 50-question development set and a frozen 200-question test set. This is enough to detect a 10-point paired difference.
- **Question construction.** Generate candidate questions from text chunks rather than graph paths, so they don't favor the graph. Have someone other than the author review them, and fix gold answers before any system runs.
- **Difficulty tags.** Tag each question by attribute (hop count, papers required, named vs implicit bridge, answer type, temporal, distractor similarity) rather than one category.
- **New categories.** Add in-domain unanswerable questions, false premises, conflicting evidence, set answers scored by F1, numeric post-processing, paraphrase and alias robustness, and corpus-wide synthesis.
- **Separate scoring.** Score retrieval (chunk recall@k), generation and citations (ALCE-style precision and recall) separately, and score abstention with a hallucination penalty.
- **Stronger baselines.** Add a long-context baseline (the whole corpus in one Gemini prompt) and the official HippoRAG 2, LightRAG and GraphRAG code next to the re-implementations.
- **Statistics and ablation.** Run 3 repetitions per system with paired bootstrap intervals, and ablate bridging, PPR and the gap loop one at a time.
- **Judge calibration.** Calibrate the faithfulness judge against about 50 human labels before reporting it.

## Quickstart

Requirements: Docker, Python 3.11+, and a Gemini API key.

```powershell
docker compose up -d neo4j postgres          # Postgres is mapped to host port 5433
copy .env.example .env                       # then set GEMINI_API_KEY
python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt

# Ingest the 35-paper corpus (prints a cost estimate first; capped at $1)
.\.venv\Scripts\python.exe -m scripts.ingest --dry-run-budget
.\.venv\Scripts\python.exe -m scripts.ingest --seed-only --index-vectors --max-budget-usd 1.00

# Web UI at http://127.0.0.1:8000
$env:RAG_MODE="live"; .\.venv\Scripts\python.exe -m uvicorn src.api.main:app
```

**Reproduce the benchmark and figures:**

```powershell
$env:PYTHONPATH=(Get-Location).Path
.\.venv\Scripts\python.exe -u -m scripts.benchmark.live_4way --no-resume      # about 27 min on the free tier
.\.venv\Scripts\python.exe -m scripts.benchmark.live_4way --summarize-only
.\.venv\Scripts\python.exe -m scripts.report.make_figures                     # charts + paired stats from the results JSON

# UI screenshots (server must be running; needs `pip install playwright` and Microsoft Edge)
.\.venv\Scripts\python.exe -m scripts.report.capture_figures

# Tests
.\.venv\Scripts\python.exe -m pytest -q
```

`capture_figures.py` saves the raw `/query` response next to each screenshot and records the commit and capture time in [docs/figures/manifest.json](docs/figures/manifest.json).

## Repository layout

| Path | Contents |
|---|---|
| [src/ingestion](src/ingestion) | PDF fetch, chunking, LLM extraction, entity resolution, ingestion pipeline |
| [src/retrieval](src/retrieval) | One module per stage: [`routing_models.py`](src/retrieval/routing_models.py) (route and intent types), [`router_llm.py`](src/retrieval/router_llm.py) (Gemini and offline router LLMs), [`router.py`](src/retrieval/router.py) (`QueryRouter`: entity linking, subject gate, template choice), [`engine.py`](src/retrieval/engine.py) (`GraphVectorEngine`: traversal, PPR, evidence-gap loop), plus Cypher templates, PPR, subject gate, coreference and opt-in experiments |
| [src/generation](src/generation) | Context assembly, generator prompts, citation gate ladder |
| [src/stores](src/stores) | Neo4j and pgvector stores, embedders, rerankers |
| [src/evaluation](src/evaluation) | Per-question grading and run summaries (`live_eval.py`), statistics (`stats.py`), competitor baselines, faithfulness judge |
| [src/api](src/api) | FastAPI service and the web UI (`static/`) |
| [scripts](scripts) | Run with `python -m scripts.<name>`: `ingest`; `benchmark/` (v1 runner, offline ablation, and `v2/` question pipeline, runner, reports); `report/` (README figures) |
| [data/benchmark](data/benchmark) | [`v2/`](data/benchmark/v2): frozen test, dev and chain question sets, guidelines, and run results. [`legacy/`](data/benchmark/legacy): the first 24-question benchmark and the offline sets |
| [data/manifest](data/manifest) | Corpus manifests and seed aliases |
| [docs](docs) | [Architecture reference](docs/architecture.md) and [figures](docs/figures/) |
| [fixes.md](fixes.md) | Log of every fix with its measured result |
| [tests](tests) | Unit tests, named by component |

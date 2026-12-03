# ArchGraph-RAG

Graph-guided retrieval-augmented generation over 35 LLM-architecture papers (2017-2026). A Neo4j knowledge graph and a pgvector/BM25 index share one chunk key, so every graph hop can be traced to the paragraph it came from. Every claim in a generated answer must cite a `[chunk_id]` that passes a citation gate.

[![60-second overview video](docs/figures/l10_answer_cite.png)](video/out/archgraph_60s.mp4)
*[Watch the 60-second overview (video/out/archgraph_60s.mp4)](video/out/archgraph_60s.mp4)*

## Headline result

On **50 hidden-hop questions** (the bridge entity between two papers is never named in the question), 3 repeats each:

| | Hybrid RAG | HippoRAG 2 | **ArchGraph-RAG** |
|---|---:|---:|---:|
| Pass rate | 60.7% | 44.0% | **65.3%** |
| Gold passages reaching the prompt | 68% | 58% | **75%** |
| Questions with all gold in the prompt | 19.3 / 50 | 12.7 / 50 | **27.3 / 50** |
| Cost per 1,000 questions | $8.72 | $6.70 | $12.88 |
| Median latency | 6.8 s | 2.5 s | 20.9 s |

- **ArchGraph-RAG leads on hidden-hop questions:** +21.3 points over HippoRAG 2 (95% interval +7.3 to +36.0, significant) and +4.7 over Hybrid RAG (95% interval -4.7 to +14.7, not significant).
- **It reaches the second hop more often.** Its graph follows entity mentions from the first paper to the second, and it gets all gold evidence into the prompt on 41% more questions than Hybrid RAG.
- **The cost is about 1.5x Hybrid RAG's, with 3x the latency.**

Details, method and caveats are in [Benchmark](#benchmark). The full problem-and-fix history is in [fixes.md](fixes.md).

**Contents:** [How it works](#how-it-works) | [Corpus and knowledge graph](#corpus-and-knowledge-graph) | [Benchmark](#benchmark) | [History of problems and fixes](#history-of-problems-and-fixes) | [Failure notes](#failure-notes) | [Limitations](#limitations) | [Quickstart](#quickstart) | [Repository layout](#repository-layout)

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

### What the benchmark configuration adds

The benchmark runs the pipeline above with these fixes switched on (flags in `scripts/benchmark/v2/run.py`). The web app still uses the default pipeline.

- **Mention-link expansion** ([mention_expansion.py](src/retrieval/mention_expansion.py)). Starting from the top passages, the graph follows entities that appear in only 2-15 chunks and are not named in the question, preferring other papers, and adds up to 10 linked passages. No LLM calls. This is how the graph reaches a hidden hop: 85% of the benchmark's hidden hops are connected through mention links, against 26% through extracted relation edges.
- **Pool rerank.** One rerank over the full vector top 20, the graph lane and the expansion passages keeps the best 6. Before this, most of that evidence was discarded before the final selection.
- **Reranker reads 2,000 characters with a multi-hop prompt.** These two settings are shared with Hybrid RAG.

## Corpus and knowledge graph

| | |
|---|---|
| Papers | 35 arXiv papers in five layers: Transformer block (7), attention and sparse compute (7), scaling and context (7), post-training and RLVR (8), inference systems and kernels (6). Listed in [corpus_35_papers.yaml](data/manifest/corpus_35_papers.yaml). |
| Text index | 620 chunks in pgvector, at most 18 core-body chunks per paper (references and appendices dropped), 768-dim `gemini-embedding-001` |
| Graph | 809 entities across 8 types, 559 semantic edges across 12 relation types, plus provenance links to chunks and papers |
| Extraction | One `gemini-3.5-flash-lite` call per chunk, constrained to the [ontology](src/schema/ontology.py) enums, with a verbatim evidence quote required on every triple |
| Shared key | `{paper_id}::s{section:02d}::c{chunk:02d}`, stored on every graph edge (`source_chunk_ids`) and every chunk row (`entity_ids`) |

The graph is sparse. Half of the semantic edges are `EVALUATED_ON` or `INTRODUCES`, and the lineage relations are rare (`EXTENDS` has 12 edges, `REPLACES_IN` has 3). This is why the vector lane runs on every query and feeds the graph lane.

## Benchmark

### Question sets

All questions were drafted blind from chunk text by separate agents, checked by verifiers, and filtered out if a model could answer them without documents ([data/benchmark/v2](data/benchmark/v2)).

| Set | Questions | Use |
|---|---:|---|
| `chain_test.json` | 50 | Hidden-hop chain questions, frozen, never used for tuning. **Headline set.** |
| `chain_dev.json` | 36 | Hidden-hop chain questions used for tuning |
| `test_set.json` | 195 | First blind test: 120 multi-hop, 35 single-fact, 40 should-decline |
| `dev_set.json` | 71 | Multi-hop tuning set |

A chain question describes a bridge entity without naming it. Paper 1 identifies the bridge, and paper 2 states the asked-for fact about it, sharing few words with the question ([GUIDELINES_CHAIN.md](data/benchmark/v2/GUIDELINES_CHAIN.md)).

### Systems and setup

- **Hybrid RAG:** dense + BM25, RRF, Gemini reranker, top 6. Same reranker settings as ArchGraph-RAG.
- **HippoRAG 2:** entity + passage graph, personalized PageRank, LLM triple filter, top 6. Its results come from the earlier 3-repeat run, since none of its components changed.
- **ArchGraph-RAG:** this project, benchmark configuration.
- Baselines are re-implementations in [competitor_baselines.py](src/evaluation/competitor_baselines.py), not the original authors' code. Every system uses `gemini-3.5-flash-lite` with no model fallback, and the same answer prompt.
- **Pass:** not declined, citations valid, and every required fact present in the answer, matched against lists of accepted phrases.
- **Intervals:** paired bootstrap over questions, with each question's pass rate averaged over its 3 repeats.

**About the grader.** A blind LLM judge (`gemini-3.1-flash-lite`, [answer_judge.py](src/evaluation/answer_judge.py)) was built to catch answers that contain the right words while hedging. On the 450 answers of the previous round it agreed with the phrase grader 98% of the time. During the final run the judge model returned 503 overload errors throughout, so the headline uses the phrase grader. On the previous round, the judge lowered ArchGraph-RAG's lead over Hybrid RAG from +5.3 to +4.0 points.

### How the results moved

| Stage | Benchmark | Hybrid RAG | HippoRAG 2 | ArchGraph-RAG |
|---|---|---:|---:|---:|
| 1. Engine built | Author-written, 24 questions (not blind) | 75.0% | 75.0% | 87.5% |
| 2. First blind test, original code | 182 questions, multi-hop pass | **54.4%** | 52.6% | 43.9% |
| 3. Optimised (F1-F4) | Chain-test, 3 repeats | 43.3% | 44.0% | **48.7%** |
| 4. Third-party review fixes (F9-F12) | Chain-test, 3 repeats | 60.7% | 44.0% | **65.3%** |

- **Stage 1** was written by the author and was not reproduced on blind questions.
- **Stage 2:** ArchGraph-RAG lost the first blind test. 77% of its failures were gold passages that never reached the prompt.
- **Stage 4:** Hybrid RAG also rose, by 17 points, because two fixes are shared reranker settings. ArchGraph-RAG rose 17 points and kept its lead.
- **Chain-dev check of the stage-4 fixes** (ArchGraph-RAG only, 36 questions): gold passages in the prompt went from 56% to 78%. Judged pass went from 44% to 75%.

### Where answers fail (chain-test, 150 answers per system)

| | Failed | Gold passage missing | All gold present, still wrong | Declined |
|---|---:|---:|---:|---:|
| Hybrid RAG | 59 | 52 | 1 | 6 |
| ArchGraph-RAG | 52 | 42 | 1 | 9 |

Retrieval is still the bottleneck. Almost every failure is a missing gold passage, usually the second hop.

## History of problems and fixes

Short version. Each fix, with its measurement, is in [fixes.md](fixes.md).

| Problem | Fix | Effect |
|---|---|---|
| Reranker saw only 8 candidates, 480 characters each | 30-40 candidates, first stage depth 20 | Hybrid gold recall 69% to 77% |
| Graph chunks always outranked vector chunks (scores on different scales) | One rerank over both lanes | ArchGraph gold recall 56% to 79% (dev) |
| Vector lane searched the router's rewrite and lost terms | Search the raw question | 66% to 76% |
| Generator declined on partial evidence | Answer each part separately | All systems +13-16 points; an earlier ArchGraph lead turned out to be a decline artefact |
| Metrics counted chunks the model never read, and silently mixed models after quota errors | Count readable passages only; no model fallback | ArchGraph all-gold 18 to 12 of 50 (honest number) |
| Final reranker never saw most of the evidence already found | Pool rerank over vector top 20 + graph + expansion | ArchGraph gold recall 59% to 69% (dev) |
| Graph traversal ignored mention links, which connect 85% of hidden hops | Mention-link expansion | Second-hop passage found on 19 vs 13 of 28 dev questions |
| Reranker read only 700 characters; half the answer phrases start later | Read 2,000 characters | Shared by all systems |
| Reranker judged passages against the whole question | Multi-hop reranker prompt | Shared by all systems |
| Phrase grader passed hedged answers | Blind LLM judge | 98% agreement; now available as a second metric |

**Tried, no gain:** a coverage-aware LLM passage selector, adding every chunk on the top graph paths, and an LLM bridge resolver with reserved slots. The bridge resolver named the bridge correctly, but its reserved slots displaced gold passages.

## Failure notes

- **The graph search mostly does not add unique evidence.** In the first blind audit, Cypher templates, bridging and PageRank found only 20 of 396 gold passages that vector search missed. The graph's gain on hidden hops comes from mention links, which earlier traversal ignored.
- **Lost evidence, not missing evidence.** Vector search found 90% of gold passages in its top 20, but only 73% reached the prompt before the pool rerank.
- **Run-to-run variance.** ArchGraph-RAG's outcome changes between repeats on 14% of questions (Hybrid RAG 10%). The router's template choice is not deterministic.
- **Single-fact questions** do not benefit: in the first blind test, ArchGraph-RAG passed 24 of 29 against 26 for Hybrid RAG, using one more LLM call.

## Limitations

- **Sample size.** 50 test questions. The lead over Hybrid RAG is not statistically significant.
- **HippoRAG 2** was not rerun with the final reranker settings. It does not use the shared reranker, so the settings would not change it, but its numbers come from an earlier run.
- **Grading.** The headline uses accepted-phrase matching. The LLM judge was unavailable for the final run.
- **Re-implemented baselines**, one domain (35 papers) and one model (`gemini-3.5-flash-lite`).
- **The web app does not use the benchmark configuration by default.** The fixes are switched on by benchmark flags.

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




# ArchGraph

https://github.com/user-attachments/assets/015f8954-2e0c-46c3-8f66-bc686b05d84d





ArchGraph is a graph-guided retrieval-augmented generation system over a 35 LLM-architecture papers (2017-2026) corpus. It answers multi-hop questions with every claim cited to a source paragraph.

**How it works.**
- **Shared key.** A Neo4j knowledge graph (809 typed entities, 6,500+ connections) and a pgvector + BM25 index share one chunk key, so every graph hop traces back to a paragraph.
- **Routing.** An LLM router links the question's entities to graph nodes and picks a Cypher template.
- **Vector lane, first.** Dense + BM25 search, fused and reranked, runs on every question. The entities in its top passages seed the graph lane.
- **Graph lane.** Cypher traverses relation paths, bridges question entities to passage seeds, and applies Personalized PageRank (PPR). IDF-weighted mentions discover relevant papers not named in the query.
- **Evidence refinement**. An evidence-gap check can trigger one additional retrieval pass.
- **Final selection.** Pooled candidates are reranked to select the best 6 passages.
- **Generation.** The model answers each part of the question and cites a chunk for every claim, and a citation gate rejects any citation the model never saw.

**Demo**: https://archgraph-woad.vercel.app/

## Benchmark results

All questions were drafted blind from the paper text, verified, and filtered out if a model could answer them from memory. Every system runs on `gemini-3.5-flash-lite` with the same answer prompt, the same 6-passage budget and the same reranker settings. HippoRAG 2 and Hybrid RAG are re-implementations in [competitor_baselines.py](src/evaluation/competitor_baselines.py).

A pass means:
- the answer was not declined;
- every citation is valid;
- every required fact is present, matched against lists of accepted phrases;
- for should-decline questions, the system declined.

Brackets are paired-bootstrap 95% intervals.

### Table 1: hidden-hop chain questions

A hidden-hop question describes a bridge entity without naming it. One paper identifies the entity, and a second paper states the asked-for fact about it. Example: *"An off-policy RL paper's related work says one open model's RL recipe discards rollouts whose likelihood is small... Name it, and how many specialised areas does its pipeline cover?"* (the bridge is DeepSeek-V3.2).

| | Hybrid RAG | HippoRAG 2 | **ArchGraph** |
|---|---:|---:|---:|
| Pass rate | 60.7% | 44.0% | **65.3%** |
| Gold passages reaching the prompt | 68% | 58% | **75%** |
| Questions with required passages in context | 38.6% | 25.4% | **54.6%** |

### Table 2: general blind test 

| Questions | Hybrid RAG | HippoRAG 2 | **ArchGraph** |
|---|---:|---:|---:|
| All | 83.7% | 59.5% | **83.7%** |
| Multi-hop (114) | 85.1% | 53.5% | **85.1%** |
| Should-decline (39) | 79.5% | 76.9% | **79.5%** |

**In short:**
- Its advantage on hidden hops comes from retrieval: it gets all the gold evidence into the prompt on **41%** more questions than Hybrid RAG.
- ArchGraph matches Hybrid RAG on general questions and leads it on hidden-hop questions, the lead is statistically significant.
- It beats HippoRAG 2 by 21-24 points on both sets.
- Evaluated on a custom, locally constructed benchmark (50 questions × 3 runs; 150+ questions × 1 run per system).

*Notes:*
- Results: [data/benchmark/v2/results](data/benchmark/v2/results). Reports: [t3_report.txt](data/benchmark/v2/analysis/t3_report.txt) and [v3_report.txt](data/benchmark/v2/analysis/v3_report.txt).

## Engineering Decisions & Evaluation

The project is organised here around core decisions, and its proposed fixes. The full log is in [fixes.md](fixes.md).

**Where the results came from:**

| Stage | Benchmark | Hybrid RAG | HippoRAG 2 | ArchGraph |
|---|---|---:|---:|---:|
| Engine built | 24 author-written questions | 75.0% | 75.0% | 87.5% |
| First blind test | Multi-hop, 182 questions | **54.4%** | 52.6% | 43.9% |
| Optimization round 1 | Hidden-hop, 50 questions, 3 repeats | 43.3% | 44.0% | **48.7%** |
| Optimization round 2 | Hidden-hop, 50 questions, 3 repeats | 60.7% | 44.0% | **65.3%** |
| Optimization round 3 | General blind, 153 questions | 83.7% | 59.5% | **83.7%** |

**1. Evaluation Reliability: Building a Reproducible Benchmark**
- Replaced an initial 24-question benchmark with blind-drafted, verified, memory-filtered questions and a frozen test split.
- Introduced 3-run evaluations, paired-bootstrap confidence intervals, and a blind LLM judge with 98% agreement across 450 graded answers.
- Fixed two evaluation bugs that had inflated gold-evidence coverage from 12/50 to 18/50.

**2. Retrieval Quality: Improving Evidence Recall**
- Expanded reranking from 8 to 30–40 candidates, improving Hybrid RAG gold recall from 69% to 77%.
- Increased the reranker context window from 480 to 2,000 characters after identifying answer-span truncation.
- Eliminated information loss from LLM query rewriting by retaining raw questions, improving gold recall from 66% to 76%.

**3. Pipeline Optimization: Preserving Retrieved Evidence**
- Identified a retrieval-to-context bottleneck: vector search recovered 90% of gold passages in its top 20, but only 73% reached the final prompt.
- Replaced incompatible graph/vector scoring with unified reranking across vector, graph, and expansion candidates.
- Combined with reranker improvements, increased chain-dev gold recall from 56% to 78%

**4. Graph Retrieval: Discovering Hidden-Hop Evidence**
- Analyzed 396 gold passages, finding only 20 uniquely retrieved through graph traversal.
- Identified a structural limitation: 85% of hidden-hop gold pairs connected through shared entity mentions, compared with only 26% through extracted relation edges.
- Implemented IDF-weighted mention-link expansion to discover unnamed second-hop papers, increasing second-hop prompt coverage from 13/28 to 19/28 questions.

**5. Grounded Generation: Isolating Retrieval vs. Reasoning Failures**
- Redesigned generation to answer multi-part questions with partial evidence, improving answer scores by 13–16 points across systems.
- Separated retrieval failures from generation failures through gold-evidence coverage analysis.
- The final run on hidden-hop questions confirms the answer step is not the limit. Only 1 of ArchGraph's 52 failed answers had all the gold evidence.

**6. Inference Scaling: Trading Cost and Latency for Hidden-Hop Discovery**
- Designed ArchGraph to spend additional inference on graph traversal, cross-paper expansion, and LLM reranking to uncover evidence missed by conventional retrieval.
- On the repeated 50-question benchmark, improved all-gold evidence coverage from 38.6% to 54.6%, with a +4.7-point strict accuracy improvement over Hybrid RAG (95% CI: −4.7 to +14.7).
- On the larger 153-question evaluation, matched Hybrid RAG's 83.7% accuracy, outperforming HippoRAG 2 by 24.2 points, at 43% higher cost and 89% higher median latency than Hybrid RAG.
- Two LLM reranker calls over up to ~35 passages at 2,000 characters each consume about 24k tokens and much of each ~20 s query; this overhead buys the hidden-hop gains, and reducing it is the largest open efficiency improvement.
- The trade-off exposes the next optimization target: adaptive inference, selectively invoking expensive graph expansion and reranking when additional evidence is needed.
- Additionally, sparse relation edges push 46% of traced template queries to T6, it would also be worth to denisfy typed relations and tighten cascade rules  

## Documentation

- [docs/architecture.md](docs/architecture.md): full stage reference, Cypher templates and tuned parameters.
- [fixes.md](fixes.md): every problem, fix and measurement, in order.
- [data/benchmark](data/benchmark): question sets, writing guidelines and raw results.

## Install and Run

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

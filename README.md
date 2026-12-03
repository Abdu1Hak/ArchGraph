# ArchGraph-RAG

[![Watch the 60-second overview](docs/figures/l10_answer_cite.png)](video/out/archgraph_60s.mp4)
*[Watch the 60-second overview (video/out/archgraph_60s.mp4)](video/out/archgraph_60s.mp4)*

## What it is

ArchGraph-RAG is a graph-guided retrieval-augmented generation system over 35 LLM-architecture papers (2017-2026). It answers multi-hop questions with every claim cited to a source paragraph.

**How it works.**
- **Shared key.** A Neo4j knowledge graph (809 entities, 559 relation edges, about 6,000 entity mentions) and a pgvector + BM25 index share one chunk key, so every graph hop traces back to a paragraph.
- **Routing.** An LLM router links the question's entities to graph nodes and picks a Cypher template.
- **Vector lane, first.** Dense + BM25 search, fused and reranked, runs on every question. The entities in its top passages seed the graph lane.
- **Graph lane.** It walks relation paths, bridges question entities to those seed entities, runs personalized PageRank, and follows rare shared entity mentions to reach a second paper the question never names.
- **Final selection.** One rerank over every candidate keeps the best 6 passages.
- **Generation.** The model answers each part of the question and cites a chunk for every claim, and a citation gate rejects any citation the model never saw.

## Benchmark results

All questions were drafted blind from the paper text, verified, and filtered out if a model could answer them from memory. Every system runs on `gemini-3.5-flash-lite` with the same answer prompt, the same 6-passage budget and the same reranker settings. HippoRAG 2 and Hybrid RAG are re-implementations in [competitor_baselines.py](src/evaluation/competitor_baselines.py).

A pass means:
- the answer was not declined;
- every citation is valid;
- every required fact is present, matched against lists of accepted phrases;
- for should-decline questions, the system declined.

Brackets are paired-bootstrap 95% intervals.

### Table 1: general blind test (153 questions, one run per system)

| Questions | Hybrid RAG | HippoRAG 2 | **ArchGraph-RAG** |
|---|---:|---:|---:|
| All | 83.7% | 59.5% | **83.7%** |
| Multi-hop (114) | 85.1% | 53.5% | **85.1%** |
| Should-decline (39) | 79.5% | 76.9% | **79.5%** |
| ArchGraph-RAG lead, all questions | 0.0 [-5.2, +5.2] | **+24.2 [+16.3, +32.7]** | |
| Cost per 1,000 questions | $7.70 | $5.94 | $11.30 |

### Table 2: hidden-hop chain questions (50 questions, 3 repeats)

A hidden-hop question describes a bridge entity without naming it. One paper identifies the entity, and a second paper states the asked-for fact about it. Example: *"An off-policy RL paper's related work says one open model's RL recipe discards rollouts whose likelihood is small... Name it, and how many specialised areas does its pipeline cover?"* (the bridge is DeepSeek-V3.2).

| | Hybrid RAG | HippoRAG 2 | **ArchGraph-RAG** |
|---|---:|---:|---:|
| Pass rate | 60.7% | 44.0% | **65.3%** |
| ArchGraph-RAG lead | +4.7 [-4.7, +14.7] | **+21.3 [+7.3, +36.0]** | |
| Gold passages reaching the prompt | 68% | 58% | **75%** |
| Questions with all gold passages in the prompt | 19.3 / 50 | 12.7 / 50 | **27.3 / 50** |
| Cost per 1,000 questions | $8.72 | $6.70 | $12.88 |

**In short:**
- ArchGraph-RAG matches Hybrid RAG on general questions and leads it on hidden-hop questions, although that lead is not statistically significant.
- It beats HippoRAG 2 by 21-24 points on both sets.
- It costs about 1.5x as much as Hybrid RAG.
- Its advantage on hidden hops comes from retrieval: it gets all the gold evidence into the prompt on 41% more questions than Hybrid RAG.

*Notes:*
- In Table 1, HippoRAG 2 was rerun with the final settings. In Table 2 it comes from an earlier 3-repeat run, because none of its components changed.
- Table 1's ArchGraph-RAG cost includes one router call that the run replayed from a log to save API quota.
- Latency is not reported, because server-overload retries during the final runs slowed every system.
- Results: [data/benchmark/v2/results](data/benchmark/v2/results). Reports: [t3_report.txt](data/benchmark/v2/analysis/t3_report.txt) and [v3_report.txt](data/benchmark/v2/analysis/v3_report.txt).

## What went wrong and how it was fixed

The project is organised here around five questions. Each question has the problems found and the measured effect of each fix. The full log is in [fixes.md](fixes.md).

**Where the results came from:**

| Stage | Benchmark | Hybrid RAG | HippoRAG 2 | ArchGraph-RAG |
|---|---|---:|---:|---:|
| Engine built | 24 author-written questions (not blind) | 75.0% | 75.0% | 87.5% |
| First blind test, original code | Multi-hop, 182 questions | **54.4%** | 52.6% | 43.9% |
| Optimisation round 1 | Hidden-hop, 50 questions, 3 repeats | 43.3% | 44.0% | **48.7%** |
| Third-party review fixes | Hidden-hop, 50 questions, 3 repeats | 60.7% | 44.0% | **65.3%** |
| Third-party review fixes | General blind, 153 questions | 83.7% | 59.5% | **83.7%** |

**1. Can the evaluation be trusted?**
- The first benchmark was 24 questions written by the author from the graph itself. Its 87.5% did not reproduce.
- It was replaced by blind-drafted, verified, memory-filtered question sets, a frozen test split, 3 repeats and paired intervals.
- Two metric bugs inflated ArchGraph-RAG. One counted chunks that graph facts cite but the model never reads. The other let runs switch to another model after quota errors. After fixing both, its "all gold in context" count fell from 18 to 12 of 50.
- A blind LLM judge was built to catch hedged answers that still contain the right words. It agreed with the phrase grader on 98% of 450 answers.

**2. Does retrieval find the evidence?**
- The reranker saw only 8 candidates and 480 characters of each. Raising that to 30-40 candidates lifted Hybrid RAG's gold recall from 69% to 77%.
- Later the window was raised to 2,000 characters, because only half of the answer phrases started within the first 700.
- Vector search used the router's rewritten query, which dropped terms. Searching the raw question lifted gold recall from 66% to 76%.

**3. Does the system keep the evidence it finds?**
- Vector search found 90% of gold passages in its top 20, but only 73% reached the prompt.
- Graph chunks always outranked vector chunks, because the two lanes scored on different scales. One joint rerank fixed that.
- Most candidates were discarded before the final selection. The fix was a single pool rerank over the full vector top 20, the graph lane and the expansion passages.
- Together with the reranker changes, chain-dev gold recall rose from 56% to 78%.

**4. Does the graph add anything vector search cannot?**
- At first, barely. Of 396 gold passages, only 20 were found by the graph alone.
- The cause was structural. The two gold chunks of a hidden-hop question connect through the bridge entity's mentions in 85% of cases, but through extracted relation edges in only 26%, and traversal ignored mentions.
- **Mention-link expansion** follows rare shared entities to the second paper. With it, the second-hop passage reached the prompt on 19 of 28 dev questions, against 13 before.

**5. Does the answer step use the evidence it gets?**
- The original prompt declined whenever evidence was partial. That prompt was behind ArchGraph-RAG's early "lead", and every system gained 13-16 points once it answered each part separately.
- The final run on hidden-hop questions confirms the answer step is not the limit. Only 1 of ArchGraph-RAG's 52 failed answers had all the gold evidence.

**Tried with no gain:**
- an LLM passage selector that aims to cover every part of the question;
- adding every chunk on the top graph paths;
- an LLM bridge resolver with reserved passage slots. It named the bridge correctly, but its slots pushed gold passages out.

## Where it underperforms

- **No clear lead over Hybrid RAG.** It ties on general questions, and its +4.7-point lead on hidden hops is within noise at 50 questions.
- **Cost.** It uses 3-4 LLM calls per question against 2 for Hybrid RAG, and costs about 1.5x as much.
- **Second hops are still often missed.** 42 of its 52 failed hidden-hop answers lacked a gold passage, usually the second-hop one.
- **Little gain from the relation graph itself.** Relation edges are sparse (559 for 809 entities), so Cypher templates and PageRank rarely find evidence that vector search misses. The gain comes from entity mentions.
- **Run-to-run variance.** On hidden-hop questions its outcome changes between repeats on 14% of questions, against 10% for Hybrid RAG. The router's template choice is not deterministic.
- **Defaults.** The web app does not use the benchmark configuration by default. The fixes are switched on by benchmark flags.
- **Scope.** One domain, one model, re-implemented baselines, and phrase-based grading.

## Documentation

- [docs/architecture.md](docs/architecture.md): full stage reference, Cypher templates and tuned parameters.
- [fixes.md](fixes.md): every problem, fix and measurement, in order.
- [data/benchmark](data/benchmark): question sets, writing guidelines and raw results.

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


**Reproduce the final benchmark** (needs Gemini API keys `GEMINI_API_KEY`, `GEMINI_API_KEY_2`, ... in `.env`; free tier: 15 requests/min, 500/day per key):

```powershell
$env:PYTHONPATH=(Get-Location).Path
# Table 2: hidden-hop chain test, 3 repeats, ArchGraph-RAG + Hybrid RAG, final settings
.\scripts\benchmark\v2\repeats.ps1 -Profile v3 -Tags v3_r1,v3_r2,v3_r3
.\.venv\Scripts\python.exe -m scripts.benchmark.v2.report_repeats --tags v3_r1 v3_r2 v3_r3 --borrow "S2_HIPPORAG2=ct_r1,ct_r2,ct_r3"
# Table 1: general blind test, one shard per key (repeat for --key-index 0..4)
.\.venv\Scripts\python.exe -m scripts.benchmark.v2.run --key-index 0 --of 5 --tag t3_r1 --set test_set.json --bucket A C --unified --raw-question --candidate-k 20 --vector-k 6 --graph-k 8 --answer-prompt v2 --rerank-depth 40 --rerank-chars 2000 --rerank-prompt v2 --pool --expand --systems S4_ARCHGRAPH S1_HYBRID S2_HIPPORAG2
.\.venv\Scripts\python.exe -m scripts.benchmark.v2.report_single --tag t3_r1
```

**Earlier 24-question benchmark, figures and tests:**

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

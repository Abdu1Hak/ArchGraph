# Engineering log: problems and architecture fixes

Each entry is one measured problem, the architectural change that addressed it, and its effect. Benchmark method and final results: [README](README.md). Stage details: [docs/architecture.md](docs/architecture.md).

## Summary

| # | Area | Problem | Architecture fix | Effect |
|---|---|---|---|---|
| 1 | Evaluation | Author-written 24-question benchmark, derived from the graph | Blind-drafted, verified, memory-filtered question sets with frozen test splits | 195 general + 50 hidden-hop test questions, 107 dev questions |
| 2 | Evaluation | "Context" metric counted chunks the generator never reads | Separate readable passage IDs from graph-fact IDs | Honest all-gold count (18 → 12 of 50) |
| 3 | Evaluation | Quota errors silently switched models mid-run | No model fallback in benchmark runs | Every answer in a run from one model |
| 4 | Evaluation | Phrase grader passed hedged answers | Blind LLM answer judge on a separate model | 98% agreement on 450 answers; second metric |
| 5 | Retrieval | Reranker saw 8 candidates × 480 characters | Rerank depth 40, first-stage depth 20 | Hybrid gold recall 69% → 77% |
| 6 | Retrieval | Reranker read 700 characters; half of answer spans start later | 2,000-character reranker window | Window covers 98% of chunks in full (was 50% of answer spans) |
| 7 | Retrieval | Vector lane searched an LLM rewrite that dropped terms | Vector lane searches the raw question | Gold recall 66% → 76% |
| 8 | Selection | Graph and vector scores on different scales | Joint rerank of both lanes | ArchGraph gold recall 56% → 79% (dev) |
| 9 | Selection | Final selection saw only lane survivors; vector top 20 discarded | Pool rerank over vector top 20 + graph + expansion | Gold recall 52% → 62% (dev) |
| 10 | Graph | Traversal ignored mention links, which hold 85% of hidden hops | Mention-link expansion through rare shared entities | Second-hop passage found 13 → 19 of 28 (dev) |
| 11 | Selection | Reranker scored passages against the whole question | Multi-part / hidden-hop reranker prompt | Hybrid gold recall 56% → 67% (dev) |
| 12 | Generation | Generator declined on partial evidence | Answer-each-part prompt | +13–16 points for every system |
| 13 | UI | Inline chunk-ID tags cluttered answers | Numbered superscripts + one reference line | Same click-to-source behaviour |

**Combined effect** (fixes 5–12, hidden-hop test set, 3 repeats): ArchGraph 48.7% → **65.3%**; chain-dev gold passages in the prompt 56% → 78%. General blind test: ArchGraph multi-hop 43.9% (original code) → **85.1%**.

---

## Evaluation

**1. Blind benchmark.** The first benchmark was written by the author from graph paths. → Questions drafted blind from chunk text by separate agents, verified, and dropped if answerable from model memory; frozen test splits; 3 repeats with paired bootstrap intervals. Sets in [`data/benchmark/v2`](data/benchmark/v2).

**2. Readable-context metric.** `context_chunk_ids` merged passage IDs with IDs cited only by graph facts, whose text is not in the prompt. → The runner records `passage_chunk_ids` and `fact_chunk_ids` separately; recall uses passages only.

**3. Single-model runs.** The rate limiter fell back to other models on daily-quota errors. → Benchmark scripts disable fallback; an exhausted key stops and resumes later.

**4. Answer judge.** Phrase matching cannot tell "X is the answer" from "X is mentioned but unconfirmed". → [`answer_judge.py`](src/evaluation/answer_judge.py): blind to system name, judges each required fact as asserted or not against the reference.

## Retrieval

**5. Reranker depth.** `GeminiApiReranker` capped candidates at 8, so a gold passage ranked 9th in RRF could never be returned. → 40 candidates, first stage 20 (`vector_candidate_k`).

**6. Reranker window.** Median gold chunk is 1,694 characters; answer phrases started within the first 700 in only 50% of cases ([`pool_analysis.py`](scripts/benchmark/v2/pool_analysis.py)). → `max_passage_chars = 2000`.

**7. Raw-question search.** The router's `vector_subquery` kept the keywords of one part of multi-part questions. → `vector_use_question`: the vector lane uses the question; the graph lane keeps the router's `graph_subquery`.

## Selection

**8. Joint lane scoring.** Graph chunks were max-normalised to 1.0 and always outranked vector chunks. → `unified_rerank`: both lanes scored in one reranker call.

**9. Pool rerank.** Vector search found 90% of gold passages in its top 20, but only 73% reached the prompt; per-lane filters dropped them before the final selection. → `pool_rerank` in [`engine.py`](src/retrieval/engine.py): one rerank over the full vector top 20, graph chunks and expansion candidates, keeping 6.

**11. Reranker prompt.** A hidden-hop passage answers one part, about an entity the question only describes. → `RERANK_PROMPTS["v2"]` in [`reranker.py`](src/stores/reranker.py): score by need for *any* part, including facts about an entity another passage names.

## Graph

**10. Mention-link expansion.** Semantic edges connect the two gold chunks of a hidden-hop question through the bridge entity in 26% of cases; `MENTIONED_IN` links do in 85% ([`graph_reachability.py`](scripts/benchmark/v2/graph_reachability.py)). Template traversal and PPR excluded mention links. → [`mention_expansion.py`](src/retrieval/mention_expansion.py): from the top 6 passages, follow entities with document frequency 2–15 not named in the question, weighted by IDF and a cross-paper bonus; up to 10 tagged candidates join the pool. No LLM calls.

## Generation and UI

**12. Answer prompt.** The original prompt declined unless evidence covered the whole question. → `GENERATION_SYSTEM_PROMPT_V2`: answer each part, connect entities across passages, name a missing part.

**13. Citation display.** Every sentence ended in a grey `paper · section` tag. → Numbered superscripts in the text; the numbered tags appear once below the answer and still open the source paragraph.

---

All fixes are on by default in `RagService.live()` and in the benchmark runner ([`run.py`](scripts/benchmark/v2/run.py)). Unit tests: `python -m pytest tests/unit -q`.

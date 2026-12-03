# Fixes log

Every change made during the benchmark-v2 work: the problem it addressed, what was done, the measured result, how trustworthy that measurement is, and its current status. Written so the audit process itself can be reviewed (see the last section).

**Status legend:** `ADOPTED` = part of the frozen benchmark configuration, switched on by a script flag. `OFF` = code exists, default off, no measured gain. `FIXED` = bug or measurement error corrected in place. `TOOLING` = scripts and infrastructure.
**Evidence quality:** `A` clean same-session comparison on 70+ questions or 3 repeats. `B` clean but small (fewer than 40 questions) or a single run. `C` some runs in the comparison silently used a second model after a key's daily quota ran out, or the metric was later found flawed. `D` code reading or offline analysis only.

**Important:** every retrieval fix below is **off by default in `src/`**. The running app (`RagService.live()`) still behaves as before; the fixes are enabled only by the flags that `scripts/benchmark/v2/run.py` and `scripts/benchmark/v2/diag_retrieval.py` pass. Last full test run: 262 passed.

---

## Summary

| ID | Area | Problem | Fix | Result | Evidence | Status |
|---|---|---|---|---|:---:|---|
| F1 | Retrieval (shared) | Reranker only ever saw the top 8 candidates, 480 characters each | Deeper reranker: 30 candidates, 700 chars, first stage depth 20 | Hybrid RAG gold recall 69% to 75-77% (dev, 71 q) | C/A | ADOPTED |
| F2 | Retrieval (ArchGraph) | Graph chunks always outranked vector chunks in the merge, whatever their relevance | `unified_rerank`: score both lanes together, keep best 6 | ArchGraph gold recall 56% to 67-79% (dev, 71 q) | C/A | ADOPTED |
| F3 | Retrieval (ArchGraph) | Vector lane searched the router's rewritten query, losing terms | `vector_use_question`: search the raw question | gold recall 66% to 76% (62 paired q) | C | ADOPTED |
| F4 | Answer step (shared) | Generator declined whenever evidence was partial | Answer prompt v2: answer each part separately | Baselines 28/31% to 44/47%, ArchGraph 44% to 44% (chain-dev) | B | ADOPTED |
| F5 | Measurement | "Context" counted chunks only graph facts cite, whose text the model never sees | Record `passage_chunk_ids` separately | ArchGraph all-gold 18/50 to 12/50; recall 68% to 58% | A | FIXED |
| F6 | Measurement | Quota exhaustion silently switched runs to another model | Disable model fallback in benchmark scripts | Main run was clean (0 fallbacks); 4 dev runs were affected | A | FIXED |
| F7 | Infrastructure | Parallel runs crashed or hung (Postgres deadlock, SQLite lock, dead key) | Staggered start, 60 s lock timeout, work-queue claims, `--use-key` | Runs complete and resume | n/a | TOOLING |
| F8 | Benchmark data | Hand-written, 24-question, graph-biased benchmark | Blind-drafted, verified, memory-filtered question sets | see section 8 | n/a | TOOLING |
| N1 | Retrieval | Hypothesis: expand from mention links | Offline test only | recovers 13-22% of missing gold | D | not built |
| N2 | Retrieval | Hypothesis: coverage-aware LLM selector | `coverage_selector` | no gain (77% vs 77-79%) | A | OFF |
| N3 | Retrieval | Hypothesis: add every chunk on the top-3 graph paths | `path_pool` | no gain (50% vs 57%) | B | OFF |
| N4 | Retrieval | Hypothesis: LLM names the hidden bridge, second search | `bridge_resolver` | no gain (53 to 53%, 56 to 58%) | B | OFF |

---

## 1. Retrieval fixes that were adopted

### F1. Reranker depth cap (affects every system that uses the reranker)
- **Problem.** `GeminiApiReranker` defaults to `max_candidates=8` and `max_passage_chars=480`. `search_hybrid_reranked` takes `min(candidate_k, cap)`, so the intended 15-candidate depth was really 8, and each passage was cut to 480 characters before scoring. A gold paragraph ranked 9th or lower in the first search stage could never be returned. The Hybrid RAG baseline had the same limit.
- **Fix.** Flags `--rerank-depth 30 --rerank-chars 700 --candidate-k 20` set the reranker attributes and the first-stage depth. Engine option `vector_candidate_k` passes `candidate_k` through. The `src/` defaults (8 / 480) are unchanged.
- **Results.**
  - Hybrid RAG, 71 dev questions, gold-paragraph recall in the final 6 passages: **69% to 75%** (some runs mixed in a second model, evidence C). In a later clean session the deeper reranker scored **77%** (all-gold on 41 of 71 questions).
  - Because Hybrid RAG gains too, this fix narrows rather than widens ArchGraph-RAG's lead.
- **Files.** `src/retrieval/engine.py` (`vector_candidate_k`), `scripts/benchmark/v2/run.py`, `scripts/benchmark/v2/diag_retrieval.py`.

### F2. Graph and vector chunks were scored on different scales (`unified_rerank`)
- **Problem.** Graph-lane chunks were ranked by a local word-overlap scorer. The merge in `assemble_context` divides those scores by the best graph score, so the top graph chunk always scored 1.0, while vector chunks carried raw Gemini scores around 0.3-0.5. In the 6-passage merge, graph chunks therefore always outranked vector chunks regardless of relevance. The two lanes also had fixed 3 + 3 slots.
- **Fix.** Engine option `unified_rerank` (with `graph_pool_k=8`, `final_k=6`). The vector chunks and 8 graph candidates go into one pool, the reranker scores them together in one call, and the best 6 are kept. One extra reranker call per question.
- **Results (71 dev questions, retrieval only, readable gold recall / questions with all gold in context).**

| Configuration | Recall | All-gold |
|---|---:|---:|
| ArchGraph-RAG, original code | 56% | 19 / 71 |
| + unified rerank + deeper reranker | 67% | 33 / 71 |
| + unified rerank + raw question (clean session) | 79% | 43 / 71 |
| Hybrid RAG + deeper reranker, same session | 77% | 41 / 71 |

  Evidence: the 56% base run was clean; the 67% run had 3 fallback-model lines; the 79% and 77% runs were clean. The honest reading is that this fix and F1/F3 brought ArchGraph-RAG level with Hybrid RAG, not past it.
- **Files.** `src/retrieval/engine.py` (`_unified_rerank_merge`).

### F3. The router's rewritten query lost recall (`vector_use_question`)
- **Problem.** The vector lane searched `RoutingDecision.vector_subquery` (an LLM rewrite), while Hybrid RAG searched the raw question. For multi-part questions the rewrite appears to keep the keywords of one part. I did not read the individual rewrites, so the mechanism is a hypothesis.
- **Fix.** Engine option `vector_use_question`; the graph lane still uses the router's `graph_subquery`.
- **Result.** 62 paired dev questions, unified rerank on, gold recall **66% (rewrite) to 76% (raw)**, all-gold 29 to 36 questions. The raw-question run was cut short by quota and its last questions ran partly on a fallback model (evidence C), so treat the size of the gain as approximate.
- **Files.** `src/retrieval/engine.py`.

### F4. Answer prompt v2 (shared by all systems)
- **Problem.** The original prompt told the generator to decline unless something in the context related to the topic. With partial evidence all three systems declined often: on chain-dev 18, 17 and 13 of 36 questions for Hybrid RAG, HippoRAG 2 and ArchGraph-RAG.
- **Fix.** `GENERATION_SYSTEM_PROMPT_V2` in `src/generation/synthesizer.py`: answer each part of a multi-part question separately, connect an entity named in one passage to its description in another, name the missing part, and decline only if no passage bears on any part. `benchmark_v2.py --answer-prompt v2` swaps it in for every system at once.
- **Results (chain-dev, 36 questions, one run each).**

| | Strict pass v1 | Strict pass v2 | Declines v1 / v2 |
|---|---:|---:|---:|
| Hybrid RAG | 28% | 44% | 18 / 9 |
| HippoRAG 2 | 31% | 47% | 17 / 5 |
| ArchGraph-RAG | 44% | 44% | 13 / 9 |

  Under v1, ArchGraph-RAG beat Hybrid RAG 6 to 0 on questions only one system passed (exact McNemar p = 0.031). Under v2 it was 3 to 3 (p = 1.0). So **the v1 advantage was largely an artefact of how often each system declined**, not of better evidence.
- **Files.** `src/generation/synthesizer.py`, `scripts/benchmark/v2/run.py`.

---

## 2. Measurement fixes

### F5. "Context" included chunks the model never read
- **Problem.** The result field `context_chunk_ids` merges passage IDs with IDs cited only by graph facts. A fact cites a chunk, but only the passage text is in the prompt. ArchGraph-RAG's "all gold in context" was therefore inflated, because baselines have no graph facts.
- **Fix.** `scripts/benchmark/v2/run.py` now also records `passage_chunk_ids` (readable) and `fact_chunk_ids`. For older result files the readable IDs are recovered as the first `len(passage_papers)` entries of `context_chunk_ids`. The retrieval-only diagnostics always used passages.
- **Result (frozen chain-test, repeat 1, 50 questions).**

| | All gold, as reported | All gold, readable | Readable gold recall |
|---|---:|---:|---:|
| Hybrid RAG | 9 | 9 | 55% |
| HippoRAG 2 | 13 | 13 | 58% |
| ArchGraph-RAG | **18** | **12** | **58%** |

  Six ArchGraph-RAG questions counted as "all gold" through fact citations only. The earlier end-to-end chain-dev claim that ArchGraph-RAG retrieves 68-72% gold against 49-57% was inflated by the same field and should not be quoted.
- **Status.** Fixed in the runner. The result files `r1`, `ch_v1` and `ch_v2` still contain the inflated field.

### F6. Silent model fallback
- **Problem.** When a key hit its daily quota the rate limiter stepped to `FALLBACK_MODEL_2/3` (a different Gemini model, then Gemma), so one run could mix models.
- **Which runs were affected (lines logged).** `dev_new` 3, `hyb_base` 5, `hyb_new` 5, `dev_raw` 5. The main test run `r1` and the clean-session runs `c_*` had zero.
- **Fix.** The benchmark scripts set the fallback list to the generation model only, so an exhausted key now raises `AllModelsExhaustedError` and the run resumes later. The `src/` defaults are unchanged.
- **Impact.** The F1-F3 gains were first measured partly in these affected runs, which is why the clean-session re-measurement above matters.

---

## 3. Infrastructure and tooling (F7)

| Problem | Fix | Where |
|---|---|---|
| Five processes started together deadlocked Postgres (`ALTER TABLE` schema check) | Staggered startup (7-18 s apart). This is a workaround; the root cause in the store's schema check is untouched | `scripts/benchmark/v2/launch.ps1`, `bench_v2_repeats.ps1` |
| SQLite embedding cache locked under concurrent writers | `timeout=60` on the connection | `src/stores/embedders.py` |
| One key exhausted its quota and its process hung | `--use-key` to run a shard on another key; audit uses claim files so surviving keys take over | `bench_v2_noctx_filter.py`, `bench_v2_audit.py` |
| Long waits in one tool call killed background processes | Repeats run under one detached driver script | `bench_v2_repeats.ps1` |
| Benchmark time and cost | Five keys in parallel, one process each, resumable checkpoints | `scripts/benchmark/v2/run.py` |
| Judge noise and cost | Faithfulness judge switched off in v2 runs (it makes no API calls but was noisy) | `scripts/benchmark/v2/run.py` |
| Progress visibility | Monitor script appends to `update.md` every 20 minutes | `scripts/benchmark/v2/monitor.ps1` |

---

## 4. Ideas tried and not adopted

All four are default-off or were never built. They are kept because the negative results shaped the conclusion.

### N1. Expansion through entity-mention links (offline, never built)
- **Idea.** The relation graph is sparse (559 edges for 809 entities) but chunk-to-entity mention links are dense (6,002). Expand from the first-pass chunks through rare shared entities.
- **Result.** On chain-dev, expansion recovered **2-5 of 23** missing gold paragraphs (9-22%) for 5-15 extra chunks. Not built.

### N2. Coverage-aware selector (`coverage_selector`, `src/retrieval/evidence_selector.py`)
- **Idea.** The reranker scores each paragraph against the whole question, but each gold paragraph answers one part. One LLM call picks the passages that together cover every part, with the graph paths as hints.
- **Result (71 dev questions, clean session).** Hybrid RAG: reranker 77%, selector 77%. ArchGraph-RAG: reranker 79%, selector with graph hints 77%. Head to head, selector-ArchGraph won all-gold on 5 questions and selector-Hybrid on 4. No gain. 7 unit tests.

### N3. Path pool (`path_pool`)
- **Idea.** Put every chunk cited by the top-3 graph paths into the final pool.
- **Result (chain-dev, 27 questions).** Recall 57% to 50%, and 59% with the selector added. Within noise. No gain.

### N4. Bridge resolver (`bridge_resolver`, `src/retrieval/bridge_resolver.py`)
- **Idea.** After pass 1, one LLM call names the missing bridge entity as 1-2 search queries; a second search fills 2 reserved passage slots.
- **Result (chain-dev, retrieval only, 36 questions; target was 77%).**

| | Recall | All-gold |
|---|---:|---:|
| Hybrid RAG | 53% | 8 / 36 |
| Hybrid RAG + bridge step | 53% | 8 / 36 |
| ArchGraph-RAG | 56% | 11 / 36 |
| ArchGraph-RAG + bridge step | 58% | 13 / 36 |

  The resolver named the bridge correctly on the 28 questions where it ran, but 5 gold paragraphs were gained and 3 pushed out by the reserved slots, and only 7% of the second-pass slots held gold. The missing paragraph was in the second search's top 1 / 2 / 4 / 8 / 20 on 10 / 21 / 28 / 38 / 59% of missing cases. The limiting step is ranking among many paragraphs that mention the same entity, not naming the entity. 6 unit tests.

### N5. Improving graph edges (reasoned, not run)
- 80% of gold paragraphs are already cited by at least one edge, so edge coverage is not the binding constraint. Re-extraction would cost 620+ calls. Not pursued.

---

## 5. Diagnostics behind the decisions

| Question | Answer | Source |
|---|---|---|
| Why did ArchGraph-RAG lose the first blind benchmark? | 77% of its failures (49 of 64) were gold paragraphs missing from context; 23% (15) had all evidence and still failed | run `r1`, 114 multi-hop questions |
| What finds the gold paragraphs? | First-stage vector top 20: 90.2%; Cypher templates 49.2%; bridging 6.1%; PPR 4.3%; final prompt 73.0% | audit, 185 questions, 396 gold paragraphs |
| What does the graph add? | Found only by one source: vector 141, templates 14, bridging 4, PPR 2 (of 396) | same |
| Where are gold paragraphs lost? | 19.7% in the vector top 20 but dropped by the reranker; 7.6% on a selected path but not chosen; 4.8% never in any pool | same |
| Does the graph help on chain questions? | Templates find 15.3% of gold that vector search misses (3.5% on weak-hop questions); bridging and PPR find 0% unique | audit, chain-dev, 72 gold paragraphs |
| Do shallow questions go through the graph anyway? | 27 of 29 single-fact questions took the full hybrid route; ArchGraph-RAG passed 24 of 29 vs 26 for Hybrid RAG, using 3.0 calls vs 2.0 | run `r1` |

---

## 6. Final measured results

**Frozen chain-test, 3 repeats, 50 questions, final configuration (F1 + F2 + F3 + F4):**

| | Mean strict pass | Per repeat | Readable gold recall | Calls | $/1K | p50 latency |
|---|---:|---|---:|---:|---:|---:|
| Hybrid RAG | 43.3% | 46 / 42 / 42 | 56% | 2.3 | 8.19 | 3.2 s |
| HippoRAG 2 | 44.0% | 44 / 40 / 48 | 58% | 2.2 | 6.70 | 2.5 s |
| ArchGraph-RAG | **48.7%** | 46 / 48 / 52 | 55% | 4.5 | 10.28 | 9.3 s |

Paired bootstrap over questions: ArchGraph-RAG minus Hybrid RAG **+5.3 points [-4.0, +15.3]**; minus HippoRAG 2 **+4.7 [-8.7, +18.7]**. Not significant. Share of questions whose outcome changed between repeats: ArchGraph-RAG 20%, HippoRAG 2 8%, Hybrid RAG 4%.

**First blind benchmark, original code and prompt (run `r1`, 182 questions after exclusions, multi-hop strict pass):** Hybrid RAG 54.4%, HippoRAG 2 52.6%, ArchGraph-RAG 43.9% (paired p = 0.065 and 0.11).

**Earlier hand-written benchmark (24 questions, author-written, graph-derived):** ArchGraph-RAG 87.5% vs 75.0% for each baseline. Not reproduced on the blind sets.

---

## 7. UI and documentation changes (not retrieval fixes)

| Change | Why |
|---|---|
| "pt is not defined" in the flow view (`funnel.js`) | `pt` was used outside its scope after every answer; now returned from `normalizeTrace` and destructured |
| Sample-question cards: white sub-heading removed, tag restyled grey, card text lightened | Requested UI polish |
| Citation tags in answers restyled grey | Requested UI polish; asset version bumped (`?v=14`) so browsers refetch |
| README rewritten around real UI screenshots (`scripts/report/capture_figures.py`), result charts (`scripts/report/make_figures.py`), `docs/architecture.md`; phase guides and the old flow doc deleted | The old README read as generated and used a Mermaid diagram instead of the real flow view |

---

## 8. Benchmark data fixes (F8)

| Step | Count |
|---|---|
| Draft questions written blind from chunk text | 337 |
| Dropped or patched by verifiers (13 dropped, 77 patched) | 324 remain |
| Answerable from model memory with no documents, dropped | 39 |
| Frozen test set | 195 (120 multi-hop, 35 single-fact, 40 should-decline) |
| Human spot-check | 13 of 20 flagged (11 because accepted-phrase lists were too narrow); 13 excluded from statistics |
| Chain questions, batch 1 | 73 drafted, 63 mechanical check, 47 semantic check, 42 after recheck, 36 after memory filter (chain-dev) |
| Chain questions, batch 2 | 117 drafted, 112 mechanical, 79 semantic, 53 after recheck, 50 after memory filter (chain-test, frozen) |

Known remaining problems: accepted-phrase lists are still narrow for many questions, so absolute pass rates are understated for every system; the main test set has only 21 strong-hop questions and the 71-question dev set none, so graph benefit could only be tested on the chain sets; chain questions were filtered for lexical hardness with BM25, a property of the question and not of any system, but still a design choice.

---

## 9. Where the audit process was weak

These are observations about how the fixes above were checked, offered as input for changing the process.

1. **Small samples and single runs.** Most comparisons used 27-71 questions and one run. At 50 questions the 95% interval is about 14 points, larger than most effects measured. Three repeats only appeared at the end.
2. **Moving baselines.** The answer prompt, reranker depth and candidate depth were changed between runs while systems were compared, so some differences came from shared components.
3. **Silent contamination.** Model fallback (F6) and the fact-citation metric (F5) both changed results without any visible warning. Neither was caught by a check; both were found by chance.
4. **Diagnosing on the test set.** The failure analysis that motivated F1-F3 used the frozen test results. The dev set was used for validation, but all of its questions are weak-hop.
5. **Proxy metrics.** Gold-paragraph recall was used to judge retrieval fixes, but the drafter's gold labels are one of several valid evidence sets, and strict pass also depends on the answer prompt (F4). The two metrics disagreed, and neither was validated against the other.
6. **No pre-registered success criterion** until the bridge-resolver test (target: 77% recall). Earlier fixes were judged after seeing results.
7. **Quota as a hidden variable.** Daily limits shaped which runs finished, and runs that were cut short (`dev_raw`, `chn_*`) were compared on partial question sets.
8. **Unit tests cover the new code but not the effect.** 13 tests cover the selector and resolver logic; nothing tests that a fix improves retrieval, only the benchmark does.

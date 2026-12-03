# Fixes log

What went wrong, what was changed, and what it did. Newest round first. Each row reads on its own; the short
notes under the table give the evidence. Older long-form notes are in git history (`git log -p fixes.md`).

**Status:** ✅ adopted (in the benchmark config) · 🧪 built, awaiting the end-to-end run · ⛔ tried, no gain (off) · 🔧 measurement or tooling fix
**Trust:** A = clean, 70+ questions or 3 repeats · B = clean but small or one run · C = partly contaminated run · D = offline analysis

All retrieval fixes are **off by default in `src/`**; benchmark scripts switch them on with flags. Unit tests: 266 pass.

---

## Where things stand (final, 3 Dec)

Chain-test, 50 hidden-hop questions, 3 repeats, phrase-graded pass:

| | Hybrid RAG | HippoRAG 2 | ArchGraph-RAG |
|---|---:|---:|---:|
| Round 1 config (F1-F4) | 43.3% | 44.0% | 48.7% |
| **Round 2 config (F1-F4 + F9-F12)** | **60.7%** | 44.0%* | **65.3%** |
| ArchGraph lead, round 2, 95% interval | +4.7 [-4.7, +14.7] | **+21.3 [+7.3, +36.0]** | |
| Gold passages in prompt, round 2 | 68% | 58% | 75% |
| Cost per 1K / p50 latency, round 2 | $8.72 / 6.8 s | $6.70 / 2.5 s | $12.88 / 20.9 s |

\* HippoRAG 2 was not rerun; none of its components changed.

**Headline (rule B):** ArchGraph-RAG leads on hidden-hop questions. It beats HippoRAG 2 significantly and Hybrid RAG by +4.7 points, which is not significant. The cost is 1.5x Hybrid RAG's.

**Gates passed before the test run** (chain-dev, ArchGraph only, 36 questions):
- Gold recall went from 56% to 78% (gate 70%).
- Judged pass went from 44% to 75% (gate 50%).

**Grader note:** the blind judge (F13) could not score the round-2 test answers. `gemini-3.1-flash-lite` returned 503 overload errors all day, and only 14 of 300 answers were judged. The headline therefore uses phrase grading, which agreed with the judge on 98% of the round-1 answers.

---

## History at a glance

| # | Round | Problem | Fix | Result | Trust | Status |
|---|---|---|---|---|:-:|:-:|
| F14 | 2 | Bridge resolver gave its new hits 2 reserved slots without rerank, which pushed out gold | `bridge_rerank`: new hits compete in one rerank against "question + missing fact" | built and unit-tested; not measured (2 extra calls, same gap as F11) | n/a | ⛔ |
| F13 | 2 | Lexical grader passed hedged answers that just named the right terms | Blind LLM judge on a different model version; headline metric | agrees with lexical on 98% of 450 answers; judge right on 8 of 9 disagreements I read | A | 🔧 |
| F12 | 2 | Reranker scored passages against the whole question, so a hidden-hop passage scored low | Reranker prompt v2: "needed for any part, incl. a fact about an entity another passage names" (all systems) | Hybrid gold recall 56% → 67% (18 q) | B | ✅ |
| F11 | 2 | Graph rarely found evidence vector search missed: traversal ignores mention links | Mention-link expansion through rare shared entities | hidden-hop (P2) recall 13 → 19 of 28 | B | ✅ |
| F10 | 2 | Final reranker saw only 6 vector + 8 graph chunks; the rest of the vector top 20 was already thrown away | `pool_rerank`: rerank full vector top 20 + graph lane + expansion once, keep 6 | ArchGraph gold recall 59% → 69% (16 q) | B | ✅ |
| F9 | 2 | Reranker read only the first 700 characters; half of the answer phrases start later | Reranker reads up to 2,000 characters (all systems) | part of F10 row; Hybrid 53% → 56% (18 q) | B/D | ✅ |
| T2 | 2 | No equal-budget control and no ceiling | `S1B_HYBRID2P` and `S0_ORACLE` | built; dropped from the final run to save quota | n/a | 🔧 |
| F8 | 1 | Hand-written, 24-question, graph-biased benchmark | Blind-drafted, verified, memory-filtered question sets | 195 test, 71 dev, 50 chain-test, 36 chain-dev | n/a | 🔧 |
| F7 | 1 | Parallel runs deadlocked or hung | Staggered start, lock timeout, resumable shards | runs complete | n/a | 🔧 |
| F6 | 1 | Quota exhaustion silently switched models mid-run | Model fallback off in benchmark scripts | 4 dev runs had been affected | A | 🔧 |
| F5 | 1 | "Context" counted chunks only graph facts cite (never shown to the model) | Record readable passage IDs separately | ArchGraph all-gold 18 → 12 of 50 | A | 🔧 |
| F4 | 1 | Generator declined whenever evidence was partial | Answer prompt v2: answer each part | Hybrid 28% → 44%; ArchGraph's v1 lead was a decline artefact | B | ✅ |
| F3 | 1 | Vector lane searched the router's rewrite and lost terms | Search the raw question | 66% → 76% gold recall | C | ✅ |
| F2 | 1 | Graph chunks always outranked vector chunks (score scales differed) | `unified_rerank` over both lanes | 56% → 79% gold recall | C/A | ✅ |
| F1 | 1 | Reranker capped at 8 candidates, 480 characters | 30 candidates, 700 characters, first stage 20 | Hybrid 69% → 77% | C/A | ✅ |
| N1-N5 | 1 | Ideas: coverage selector, path pool, bridge resolver, more edges | built or analysed | no gain | A-D | ⛔ |

---

## Round 2: the third-party review

The review's diagnosis: the graph adds little unique evidence, and the pipeline throws away evidence it already
found. Both checked out. Each item below is problem → evidence → fix → result.

### Graph reachability (diagnostic behind F11)
- **Question.** Can the graph connect the two gold chunks of a chain question through the hidden bridge entity?
- **Answer** (86 chain questions, `graph_reachability.py`, trust D):

| Route from P1 through the bridge to P2 | Connected |
|---|---:|
| Mention links (`MENTIONED_IN`) | **73 / 86 (85%)** |
| Semantic edges | 22 / 86 (26%) |

- **Meaning.** The graph does represent the hops the benchmark asks about, but only in the mention links, and
  traversal and PPR skip those links. A bridge entity appears in about 14 chunks (median), so following it is cheap.

### F9. Reranker window
- **Problem.** The Gemini reranker saw the first 700 characters of each passage. The median gold chunk is 1,694.
- **Evidence.** Answer phrases start within 700 characters in only 107 of 213 cases (50%); 480 chars: 31%
  (`pool_analysis.py`, trust D).
- **Fix.** `--rerank-chars 2000` (covers 99% of chunks). Shared by every system that uses the reranker.
- **Cost.** Roughly 2.5 times more reranker input tokens.

### F10. Pool rerank (evidence selection)
- **Problem.** `_unified_rerank_merge` reranked only the 6 vector + 8 graph chunks that survived earlier filters.
- **Fix.** `pool_rerank` (`engine.py`): one rerank over the full vector top 20, the graph lane and F11's
  candidates; keep 6. Same number of reranker calls as before.
- **Result** (chain-dev, retrieval only, trust B): ArchGraph gold recall **52% → 62%** (28 q, with F9).

### F11. Mention-link expansion (graph utility)
- **Problem.** The bridge to the second paper is usually a shared entity mention, not an extracted relation.
- **Fix.** `src/retrieval/mention_expansion.py`. From the top 6 passages, follow entities that appear in 2-15
  chunks, skip entities the question already names, prefer other papers. Add the best 10 to the pool, each
  tagged "[Graph link: mentions X, also in the passage from Y]". No LLM calls.
- **Evidence** (offline, trust D). For questions whose P2 is missing from the vector top 20, expansion's top 10
  holds P2 in 7 of 16 (dev) and 7 of 21 (test). Settings were chosen on dev only.
- **Result** (chain-dev, 28 paired q, trust B): P2 in the prompt **13 → 19** (Hybrid RAG: 14).

### F12. Reranker prompt v2
- **Problem.** The reranker prompt rewarded passages that "directly answer" the whole question. A hidden-hop
  passage answers one part about an entity the question never names.
- **Fix.** `RERANK_PROMPTS["v2"]` in `src/stores/reranker.py`, `--rerank-prompt v2`. Shared by all systems.
- **Result** (chain-dev, retrieval only, trust B):

| Configuration | Gold recall | All gold | Questions |
|---|---:|---:|---:|
| Hybrid RAG, old config | 53% | 4 | 18 |
| Hybrid RAG + F9 + F12 | 67% | 7 | 18 |
| Hybrid 2-pass + F9 + F12 (equal-budget control) | 75% | 9 | 18 |
| ArchGraph-RAG, old config | 59% | 5 | 16 |
| ArchGraph-RAG + F9-F12 | **81%** | **10** | 16 |
| Hybrid 2-pass + F9 + F12, same 16 | 75% | 8 | 16 |

  The +6 points over the equal-budget control is the part credited to the graph. 16 questions is small: 3 of 5
  API keys hit the daily quota before the dev run finished.

### F13. Blind answer judge
- **Problem.** chainI-010 passed the lexical grader while saying the comparison was not in the evidence.
- **Fix.** `src/evaluation/answer_judge.py` + `judge.py`. Inputs: question, reference, required facts, answer.
  It never sees the system name. Model `gemini-3.1-flash-lite` (own quota, no fallback). A fact counts only if the
  answer commits to it.
- **Result** (ct_r1-r3, 450 answers, trust A). Agreement with lexical grading: 98%. The 9 disagreements: 7
  lexical-only passes (hedged answers), 2 judged-only (correct answers in unlisted words). I read all 9: the judge
  was right on 8; it wrongly failed one correct HippoRAG 2 answer (chainH-012). ArchGraph lost 3 lexical passes.
- **Meaning.** Grading was not the main source of noise, but the judged pass is now the headline metric.
- **Gold-chunk recall** stays as a retrieval proxy only. chainF-016 shows a correct answer from other passages.

### F14. Bridge resolver, selection fixed
- **Problem** (N4). The resolver named the bridge correctly, but only 7% of its reserved-slot hits were gold.
- **Fix.** `bridge_rerank`: second-search hits join the current 6, and one rerank against "question + still
  needed: <missing fact>" keeps the best 6. No reserved slots. Off by default.
- **Status.** Not measured. It costs 2 more LLM calls per question, and F11 tackles the same gap with none.

### T2. Equal-budget control and oracle
- `S1B_HYBRID2P`: Hybrid RAG + a pseudo-relevance second search (question + top 2 passages) + one more rerank.
  This matches ArchGraph's extra calls, so any remaining lead comes from graph structure, not extra calls.
- `S0_ORACLE`: the generator reads only the gold passages. This is the ceiling for generation and grading.

---

## Final run log (3 Dec)

| Step | Requests | Result |
|---|---:|---|
| 1. Chain-dev retrieval, ArchGraph only | ~40 | gold recall 56% → 78% |
| 2. Chain-dev end to end, ArchGraph only | ~115 | judged pass 44% → 75% |
| 3. Chain-test, ArchGraph + Hybrid, 3 repeats | ~900 | table above |

- **Two shards of repeat 3** stopped after three 429 "identical request" errors. The rate limiter treats three 429s in a row as daily-quota exhaustion. They resumed on the same keys.
- **503 overload errors** were handled by 6 retries per call, plus automatic shard resume.
- **Cancelled:** the 4-system x 3-repeat plan from 2 Dec. It would have spent quota on setups that were not needed.

---

## Round 1 notes (condensed)

- **Main diagnosis** (run r1, 114 multi-hop questions): 77% of ArchGraph failures were gold passages missing from
  context. Vector top 20 finds 90.2% of gold; only 73.0% reached the prompt. Gold found by only one source: vector
  141, Cypher templates 14, bridging 4, PPR 2 (of 396).
- **First blind benchmark** (original code): Hybrid 54.4%, HippoRAG 2 52.6%, ArchGraph 43.9% multi-hop strict.
- **Earlier 24-question benchmark** (author-written): ArchGraph 87.5% vs 75.0%. Not reproduced on blind sets.
- **N1** mention expansion was tested offline only (9-22% of missing gold). F11 builds it, with rarity and
  question-entity filters, and feeds a reranker that can now see the whole pool (F10).
- **N2** coverage selector 77% vs 77-79%. **N3** path pool 50% vs 57%. **N4** bridge resolver 56% → 58%.
  **N5** more semantic edges: not pursued (80% of gold already cited by an edge, yet only 26% of chains connect).

## Process lessons

1. Fewer than 40 questions gives roughly ±14-point intervals. Use 3 repeats and paired bootstrap.
2. Change shared parts (reranker, prompts) for every system at once, and compare against an equal-budget control.
3. Contamination hides: model fallback (F6), fact-citation context (F5) and lexical grading (F13) all needed checks.
4. Tune on dev, report on test; set the success criterion before the run.
5. The daily quota decides which runs finish. Budget requests before launching (one v3 repeat ≈ 110 per key).

## Reproduce

| What | Command (`python -m scripts.benchmark.v2.<name>`) |
|---|---|
| Graph reachability | `graph_reachability` → `analysis/graph_reachability.json` |
| Reranker window, pool coverage, expansion | `pool_analysis` → `analysis/pool_analysis.json` |
| Retrieval-only configs | `diag_batch.ps1 -Configs "<tag>\|<flags>;;..."`, then `diag_score --tags ...` |
| Judge saved answers | `judge --tags ct_r1 --key-index i --of 5` |
| Report | `report_repeats --tags ct_r1 ct_r2 ct_r3` |

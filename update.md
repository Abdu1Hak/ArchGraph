# Benchmark v2 progress

Schedule (from go): drafting 30m -> validate 3m -> verify 15m -> runner 20m -> filter 4m -> spot-check 5m -> run 1 30m -> stats 20m (~2h07 total)

Update #1 (20:30): 0 of ~380 draft questions written. Stage 1 (drafting) started, 0 of 30 min. 5 blind agents launched: cross, arch, post, infra, neg.
[20:33] drafting/neg: 20 of 60 questions written
[20:35] drafting/cross: 5 of 52 questions written
[20:36] drafting/cross: 12 of 52 questions written
[20:36] drafting/neg: 60 of 60 questions written
[20:37] drafting/arch: 13 of 90 questions written
[20:37] drafting/post: 20 of 70 questions written
[20:38] drafting/cross: 19 of 52 questions written
[20:38] drafting/post: 34 of 70 questions written
[20:39] drafting/post: 70 of 70 questions written
[20:39] drafting/cross: 27 of 52 questions written
[20:40] drafting/arch: 45 of 90 questions written
[20:40] drafting/infra: 32 of 66 questions written
[20:41] drafting/cross: 41 of 52 questions written
[20:41] drafting/infra: 32 of 66 questions written
[20:42] drafting/cross: 45 of 52 questions written
[20:42] drafting/infra: 66 of 66 questions written
[20:43] drafting/cross: 50 of 52 questions written
[20:43] drafting/arch: 89 of 90 questions written
[20:43] drafting/arch: 89 of 90 questions written
[20:43] drafting/cross: 52 of 52 questions written
Update #2 (20:44): drafting done, 337 of ~380 questions written (A 228 / B 44 / C 60 incl. 20 false-premise). Stage 1 finished. Stage 2 (validate+merge) done. Stage 3 (verification) starting, 0 of 15 min.
[20:47] verify/3: 56 of 56 checked
[20:47] verify/5: 14 of 56 checked
[20:48] verify/2: 56 of 56 checked
[20:48] verify/4: 56 of 56 checked
[20:48] verify/1: 57 of 57 checked
[20:48] verify/5: 56 of 56 checked
[20:49] verify/1: 57 of 57 checked
[20:50] verify/6: 15 of 56 checked
[20:50] verify/6: 56 of 56 checked
[20:51] verify/6: 56 of 56 checked
Update #3 (20:51): verification done, 15 of 15 min target (6 verifiers finished). Pool built: see counts in next update. Stage 4 (runner changes) starting, 0 of 20 min.
Update #4 (20:58): pool of 324 verified questions built (13 dropped, 77 patched), 6 of 6 verifiers done. Stage 4 runner written (scripts/benchmark_v2.py, 5 processes, 1 key each). Stage 5 memory filter: 140 of 284 checked (21 answerable from memory so far), ~40% of 4 min target.
Update #5 (21:01): memory filter done, 284 of 284 checked, 39 dropped (answerable without retrieval). Test set frozen at 195 questions (A 120: 21 strong-hop + 99 weak-hop / B 35 / C 40). Spot-check file ready: data/benchmark/v2/spot_check_20.md. Stage 7 (run 1, 195 x 3 systems, 5 keys) started, 0 of 30 min.
Update #6 (21:26): run r1 571 of 585 queries done (S1_HYBRID 195, S2_HIPPORAG2 195, S4_ARCHGRAPH 181). Stage 7 at 20 of ~30 min target. Error lines: 0.
Update #6 (21:38): run r1 complete, 585 of 585 queries done (goal ~30 min). Spot-check reviewed: 13 of 20 flagged, mostly accepted-phrase lists too narrow. Stage 8 (stats) started.
Update #7 (21:46): run r1 585 of 585 queries done (S1_HYBRID 195, S2_HIPPORAG2 195, S4_ARCHGRAPH 195). Stage 7 at 40 of ~30 min target. Error lines: 0.
Run r1 complete.
Update #7 (23:05): r1 benchmark done; retrieval diagnosis done (77% of ArchGraph failures = gold paragraphs missing from context). Code fixes added behind flags (unified rerank, deeper reranker). Dev-set retrieval runs hit daily quota on 3 of 5 keys; stopped. Model fallback now disabled in scripts.
[00:11] chain/B: 7 of 25 written
[00:13] chain/C: 8 of 25 written
[00:14] chain/A: 7 of 25 written
[00:15] chain/C: 12 of 25 written
[00:16] chain/C: 18 of 25 written
[00:17] chain/A: 17 of 25 written
[00:17] chain/A: 16 of 25 written
[00:33] chain/B: 19 of 25 written
[00:35] chain/D: 9 of 25 written
[00:38] chain/D: 9 of 25 written
Update #8 (00:44): coverage selector built+tested on dev: no recall gain (77% vs 77-79%). Step 1 of 3: chain-question drafting done by 4 blind agents. Next: semantic verification, then end-to-end dev run, then answer-prompt v2.
[00:47] verify-chain/1: 20 of 32 checked
[00:47] verify-chain/1: 32 of 32 checked
[00:48] verify-chain/2: 10 of 31 checked
[00:48] verify-chain/2: 31 of 31 checked
Update #9 (00:51): chain questions: 73 drafted, 63 pass mechanical check, 47 pass semantic verification, memory filter applied. chain_set.json built (see count in next update). Next: end-to-end runs (Hybrid vs ArchGraph, improved config) on dev + chain set.
Update #10 (01:23): chain set (36) end-to-end: ArchGraph retrieves more gold (68-72% vs 49-57%), strict pass 44% vs 28-31% (prompt v1) but ties at 44-47% under prompt v2. Micro-tweaks (path pool, selector) inside noise on 27 questions; stopped tweaking. Plan: freeze config, expand chain questions to 100+ (6 more blind drafters), 3 repeated runs per system on a frozen chain-test set. Daily quota nearly exhausted; resumes tomorrow.
[01:31] chain/F: 8 of 25 written
[01:31] chain/G: 25 of 25 written
[01:31] chain/H: 14 of 25 written
[01:32] chain/E: 25 written (13 pass check, fixing rest)
[01:33] chain/I: 25 of 25 written
[01:33] chain/F: 14 of 25 written
[01:34] chain/E: 24 of 25 written, all pass check
[01:34] chain/H: 18 of 25 written
[01:34] chain/F: 17 of 25 written
[01:35] chain/F: 20 of 25 written
[01:35] chain/I: 25 of 25 written
[01:35] chain/F: 21 of 25 written
[01:36] chain/I: 22 of 25 written
[01:38] chain/J: 4 of 25 written
[01:40] chain/J: 7 of 25 written
[01:43] verify-chain2/1: 19 of 38 checked
[01:45] verify-chain2/1: 38 of 38 checked
[01:46] verify-chain2/3: 10 of 37 checked
[01:46] verify-chain2/3: 20 of 37 checked
[01:46] verify-chain2/3: 30 of 37 checked
[01:46] verify-chain2/3: 37 of 37 checked
[01:46] verify-chain2/2: 37 of 37 checked
Update #11 (01:53): second chain batch drafted (112), verified (22 keep/57 fix/33 drop), re-checked, memory-filtered. chain_test.json frozen (new questions), chain_dev.json = original 36. Next: freeze config and run 3 repeats per system on chain_test once quota resets.
[15:23] repeats driver: ct_r2 finished (all shard processes exited)
[15:31] repeats driver: ct_r3 finished (all shard processes exited)

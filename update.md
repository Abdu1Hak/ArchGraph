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

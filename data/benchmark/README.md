# Benchmark data

| Folder | What it is |
|---|---|
| `v2/` | The current benchmark: frozen question sets, writing guidelines, and run results |
| `legacy/` | The first benchmark: 24 author-written questions with their results, the 106-question bank they came from, and the offline-benchmark question sets |

## v2 contents

| File | Purpose |
|---|---|
| `test_set.json` | 195 frozen test questions: 120 multi-hop, 35 single-fact, 40 should-decline |
| `dev_set.json` | 71 multi-hop questions used for tuning (never part of the test set) |
| `chain_test.json` | 50 frozen genuine chain questions, drafted after the dev results were seen, never used for tuning |
| `chain_dev.json` | 36 chain questions used for tuning |
| `pool.json` | The verified pool the test and dev sets were drawn from |
| `excluded.json` | 13 test questions removed after a human spot-check, with reasons |
| `GUIDELINES.md`, `GUIDELINES_CHAIN.md` | The rules given to the blind question-drafting agents |
| `results/` | Per-key result files of each run (minified JSON): `r1` first blind run; `ct_r1`..`ct_r3` frozen chain-test repeats |

## Regenerable (not tracked)

`chunks/` (indexed chunk text, from `python -m scripts.benchmark.v2.export_chunks`), plus the drafting, verification, memory-filter, audit, trace and log folders. They are listed in `.gitignore`.

## How the pieces connect

```
export_chunks -> (blind drafting) -> validate_drafts / chain_check -> (verification) -> memory_filter -> select_set
                                                                                            |
run (3 systems, 5 API keys) -> results/ -> report / report_repeats        audit, diag_retrieval -> audit_report
```

Every command is `python -m scripts.benchmark.v2.<name>`; `launch.ps1` and `repeats.ps1` start the multi-key runs; `report_repeats` and `report_single` summarise them; `judge` grades saved answers.

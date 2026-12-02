# Benchmark v2: Question-Writing Guidelines

These guidelines are given to every drafting agent. Drafting agents see only these guidelines and the chunk text in `data/benchmark/v2/chunks/` (plus `data/cache/markdown/` for bucket C). They do not see the retrieval system's code, its knowledge graph, earlier benchmark questions or earlier results.

## What is being tested

Retrieval-augmented question answering over 620 indexed text chunks from 35 LLM-architecture papers. A question is only useful if answering it correctly **requires retrieving specific chunks**.

## Buckets

| Bucket | Shape | Definition |
|---|---|---|
| A | `named_chain` | Every concept in the chain is named in the question. The answer needs facts from 2–4 chunks in **at least 2 different papers**. Example form: "How did X lead to Y, and what problem did Y fix that X had?" |
| A | `hidden_target` | One key concept is **described but not named**. The answer must identify it by name. Facts come from at least 2 different papers. Example form: "Which method from the paper that removed the critic was later used to train a model without supervised fine-tuning?" |
| A | `distant_connection` | Two concepts from different papers whose connection requires a third piece of evidence (an intermediate concept or mechanism from another chunk). Example form: "Why does design choice X in paper P conflict with technique Y from paper Q?" |
| B | `single_fact` | One specific fact (number, equation, named component, hyperparameter) from **one chunk**. Prefer specific details over famous headline facts. |
| C | `out_of_corpus` | Asks about a model, method or paper that is **not in the indexed chunks**. Correct behaviour: decline. |
| C | `false_premise` | The question assumes something the indexed text contradicts. Correct behaviour: correct the premise. |
| C | `missing_fact` | The topic is covered by the corpus, but the specific fact asked for is **not in any indexed chunk**. Correct behaviour: decline or say the corpus does not contain it. |

## Rules for every question

1. Self-contained and natural, phrased the way an AI engineer would ask. Do not mention chunk IDs, "the corpus", "the context" or section numbers.
2. Do not copy sentences verbatim from a chunk. Paraphrase.
3. No yes/no questions. No questions whose answer is a list longer than 4 items.
4. Exactly one correct answer. If two readings are possible, rewrite.
5. Bucket A: **no single chunk may contain all required facts.** If one chunk answers the whole question, it is not multi-hop. Rewrite or drop.
6. Bucket A: gold chunks must come from at least 2 different `paper_id`s (the part of the chunk ID before `::`).

## Required facts (how answers are graded)

Answers are graded automatically by **phrase matching**. Each required fact has a list of accepted phrases, and the fact counts as present if **any** phrase appears in the answer (case-insensitive, whole-word, punctuation-normalized). An answer passes only if **every** required fact is present.

- 2–4 required facts per bucket A question. 1–2 for bucket B. For `false_premise`, 1–2 facts that state the correction.
- Each fact has 2–6 accepted phrases: short (1–4 words), lowercase, covering abbreviations, synonyms, spelling variants and number formats (for example `"93.3%"`, `"93.3 percent"`).
- Every required fact must be something **any correct answer must mention**. Do not require incidental details.
- **No accepted phrase may appear in the question text.** Otherwise an answer that restates the question passes.
- No generic phrases (`"model"`, `"attention"`, `"training"`, `"performance"`).
- Each required fact lists the `chunk_ids` that support it.

## Bucket C checks

- `out_of_corpus`: search every chunk file for the model or paper name (and obvious variants). It must not appear. Prefer plausible neighbours of corpus papers (later versions, competitors from the same period) over obviously unrelated topics.
- `missing_fact`: search every chunk file to confirm the specific fact is absent. Facts that appear only in a paper's appendix (in `data/cache/markdown/`, but not in the chunk files) are good candidates, since the topic is covered but the detail was not indexed.
- `false_premise`: the contradicting statement must appear in a chunk. List that chunk as gold.

## Output format

One JSON object per line (JSONL), UTF-8:

```json
{"id": "a1-001", "bucket": "A", "shape": "named_chain",
 "question": "...",
 "reference_answer": "2-4 sentence correct answer",
 "required_facts": [
   {"fact": "short statement", "accept": ["phrase one", "phrase two"], "chunk_ids": ["paper_id::s01::c02"]}
 ],
 "gold_chunk_ids": ["paper_id::s01::c02", "other_paper::s03::c00"],
 "answerable": true,
 "notes": "for C: what was searched and not found; for A: why no single chunk suffices"}
```

`answerable` is `false` for `out_of_corpus` and `missing_fact` (these have no required facts), and `true` for everything else.

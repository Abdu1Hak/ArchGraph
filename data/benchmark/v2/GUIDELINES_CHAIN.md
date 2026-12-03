# Benchmark v2: Guidelines for genuine chain questions ("strong" multi-hop)

Read `GUIDELINES.md` first. Everything there applies (blind protocol, required-fact format, phrase rules, JSONL fields). This file only adds what a **chain question** is. Use `bucket: "A"`, `shape: "strong_chain"`, `answerable: true`.

## Definition

A chain question needs a **bridge entity** that the question does NOT name:

1. A fact in paper/chunk **P1** identifies or describes the bridge entity (for example "the optimizer variant that removed the critic").
2. The question refers to the bridge entity only by that description.
3. The answer requires a fact about the bridge entity that is stated in a **different paper's chunk P2**, which does not repeat the description used in the question.

Good shape: "Which technique introduced to fix <problem described in P1> also <something stated only in P2>?" or "The method that <description from P1> was later used by a model that <fact in P2>. What <detail in P2>?"

The question must NOT be answerable by searching for the question's words alone: the P2 chunk should share few words with the question. A search engine that matches the question text finds P1 easily and P2 only after it learns the bridge entity's name.

## Required extra field

`"bridge": "<name of the unnamed bridge entity>"` and optionally `"bridge_aliases": ["alias", ...]`.

- The bridge name (and every alias) must NOT appear in the question text.
- The bridge name (or an alias) must appear in the text of **at least two gold chunks that come from different papers**.
- List the chunks in the order of the chain: `gold_chunk_ids[0]` is the P1 chunk (identifies the bridge), the last is the P2 chunk (the fact asked for).

## Mechanical check (run it, fix every error)

    .\.venv\Scripts\python.exe -m scripts.benchmark.v2.chain_check data/benchmark/v2/drafts/<yourfile>.jsonl

It runs the standard validator plus: bridge present in 2+ papers' gold chunks, bridge absent from the question, and a **lexical-hardness check**: a BM25 search of the question over all chunks must rank at least one gold chunk in the top 15 (the anchor) and at least one gold chunk below rank 25 (the hidden hop). If the P2 chunk ranks in the top 25, the question is too easy: make the description of the bridge vaguer, or ask for a detail of P2 that the question's wording does not echo.

## Self-check before keeping a question

1. Quote the sentence in P1 that identifies the bridge and the sentence in P2 that gives the asked-for fact.
2. Could someone answer without knowing the bridge? If yes, rewrite.
3. Is there exactly one bridge entity that fits the description? If two fit, add detail to the description.
4. Required facts: 1 fact must come from P1 (the bridge's identity, accepted phrases = its name and aliases) and 1-2 from P2. Phrases 1-4 words, lowercase, never in the question.

## Output

JSONL with `"shape": "strong_chain"` and the extra fields. IDs: prefix given in your task. Append one progress line to `update.md` after each save (see your task).

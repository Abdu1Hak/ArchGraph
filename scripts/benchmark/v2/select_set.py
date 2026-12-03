"""Select the frozen benchmark v2 test set from the verified pool.

Inputs : data/benchmark/v2/pool.json, data/benchmark/v2/noctx/shard_*.jsonl (memory filter)
Outputs: data/benchmark/v2/test_set.json   the frozen test set (selection is seeded, no system results used)
         data/benchmark/v2/spot_check_20.md   20 random questions for human review

Selection rules
  * answerable questions that the tested model answers from memory alone (all required facts present
    with no context) are dropped: they do not test retrieval
  * bucket A: 40 per shape (named_chain / hidden_target / distant_connection), strong multi-hop first,
    then weak, seeded shuffle within each tier
  * bucket B: 40 single-fact questions, seeded
  * bucket C: 14 out_of_corpus + 13 missing_fact + 13 false_premise, seeded
"""
from __future__ import annotations

import glob
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "data" / "benchmark" / "v2"
SEED = 20260101
QUOTA = {("A", "named_chain"): 40, ("A", "hidden_target"): 40, ("A", "distant_connection"): 40,
         ("B", "single_fact"): 40,
         ("C", "out_of_corpus"): 14, ("C", "missing_fact"): 13, ("C", "false_premise"): 13}


def chunk_text() -> dict[str, str]:
    out = {}
    for f in glob.glob(str(V2 / "chunks" / "*.md")):
        t = Path(f).read_text(encoding="utf-8")
        for m in re.finditer(r"^## \[([^\]]+)\]\n(.*?)(?=^## \[|\Z)", t, flags=re.M | re.S):
            out[m.group(1)] = m.group(2).strip()
    return out


def main() -> int:
    pool = json.loads((V2 / "pool.json").read_text(encoding="utf-8"))
    mem = {}
    for f in glob.glob(str(V2 / "noctx" / "shard_*.jsonl")):
        for line in Path(f).read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                r = json.loads(line)
                mem[r["id"]] = r
    flagged = {i for i, r in mem.items() if r["memory_pass"]}
    untested = [q["id"] for q in pool if q["answerable"] and q["required_facts"] and q["id"] not in mem]
    print(f"memory-answerable (dropped): {len(flagged)} of {len(mem)} tested; untested: {len(untested)}")
    rng = random.Random(SEED)
    chosen = []
    for (bucket, shape), n in QUOTA.items():
        cands = [q for q in pool if q["bucket"] == bucket and q["shape"] == shape and q["id"] not in flagged
                 and q["id"] not in untested]
        rng.shuffle(cands)
        cands.sort(key=lambda q: 0 if q.get("hop_quality") == "strong" else 1)  # stable: strong first
        take = cands[:n]
        print(f"{bucket}/{shape}: pool {len(cands)} -> {len(take)} (strong {sum(q.get('hop_quality') == 'strong' for q in take)})")
        chosen += take
    for q in chosen:
        q["memory_frac"] = mem.get(q["id"], {}).get("memory_frac")
    rng.shuffle(chosen)
    (V2 / "test_set.json").write_text(json.dumps({"seed": SEED, "n": len(chosen), "questions": chosen},
                                                  indent=1, ensure_ascii=False), encoding="utf-8")
    print("test set:", len(chosen), dict(Counter(q["bucket"] for q in chosen)))
    print("hop quality (A):", dict(Counter(q["hop_quality"] for q in chosen if q["bucket"] == "A")))

    ct = chunk_text()
    spot = random.Random(SEED + 1).sample(chosen, 20)
    lines = ["# Benchmark v2: 20-question spot-check\n",
             "Reply in chat with only the numbers of bad questions and a reason, e.g. `7: gold answer wrong`, "
             "or `none bad`.\n",
             "\nA question is **bad** if any of these hold:\n",
             "1. The reference answer or a required fact contradicts the quoted passages.\n",
             "2. More than one answer would be correct (the question is ambiguous).\n",
             "3. (Bucket A) a single quoted passage is enough to answer the whole question.\n",
             "4. A required fact is something a correct answer could reasonably leave out, or the accepted phrases "
             "miss an obvious correct wording.\n",
             "5. (Bucket C) the answer to the question IS actually in the passages, or the question should not be "
             "declined.\n"]
    for i, q in enumerate(spot, 1):
        lines.append(f"\n---\n## {i}. `{q['id']}`  [{q['bucket']} / {q['shape']}]\n**Question:** {q['question']}\n\n"
                     f"**Reference answer:** {q['reference_answer']}\n\n")
        if q["required_facts"]:
            lines.append("**Required facts (answer must contain ANY phrase of EACH fact):**\n")
            for f in q["required_facts"]:
                lines.append(f"- {f['fact']}  ->  {f['accept']}\n")
        else:
            lines.append("**Correct behaviour: decline** (the information is not in the indexed passages).\n")
        if q.get("notes"):
            lines.append(f"\n*Drafter notes:* {q['notes']}\n")
        for cid in q["gold_chunk_ids"]:
            lines.append(f"\n> **[{cid}]**\n> " + ct.get(cid, "(missing)").replace("\n", "\n> ")[:1800] + "\n")
    (V2 / "spot_check_20.md").write_text("".join(lines), encoding="utf-8")
    print("spot-check ids:", [q["id"] for q in spot])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

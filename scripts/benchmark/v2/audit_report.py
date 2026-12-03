"""Summarise scripts.benchmark.v2.audit records: which retrieval mode contributes gold paragraphs, and where they are lost."""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
def main() -> int:
    recs = {}
    AUDIT_DIR = sys.argv[1] if len(sys.argv) > 1 else "audit"
    for f in glob.glob(str(ROOT / "data" / "benchmark" / "v2" / AUDIT_DIR / "rec_k*.jsonl")):
        for l in Path(f).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                recs[r["qid"]] = r
    R = list(recs.values())
    print(f"{len(R)} questions audited ({sum(r['set'] == 'dev' for r in R)} dev, {sum(r['set'] == 'test' for r in R)} test)\n")

    tot = 0
    c: Counter = Counter()
    only: Counter = Counter()
    lost: Counter = Counter()
    for r in R:
        for g in r["gold"]:
            tot += 1
            S = {k: g in set(r[k]) for k in ("rrf20", "rrf30", "tmpl_chunks", "bridge_chunks", "ppr_chunks", "sel_path_chunks",
                                             "graph_chunks", "vector_chunks", "final_context")}
            S["graph_pool"] = S["tmpl_chunks"] or S["bridge_chunks"] or S["ppr_chunks"]
            S["any_pool"] = S["graph_pool"] or S["rrf20"]
            for k, v in S.items():
                c[k] += v
            # unique contributions to the candidate pool
            for k in ("rrf20", "tmpl_chunks", "bridge_chunks", "ppr_chunks"):
                if S[k] and not any(S[o] for o in ("rrf20", "tmpl_chunks", "bridge_chunks", "ppr_chunks") if o != k):
                    only[k] += 1
            # where gold chunks that were in some pool are lost
            if S["any_pool"] and not S["final_context"]:
                lost["in a candidate pool, not in final context"] += 1
                if S["graph_pool"] and not S["sel_path_chunks"]:
                    lost["  graph pool, but not on the top-3 selected paths"] += 1
                if S["sel_path_chunks"] and not S["graph_chunks"]:
                    lost["  on a selected path, but not chosen as a graph chunk"] += 1
                if S["rrf20"] and not S["vector_chunks"]:
                    lost["  in vector top-20, but not kept by the reranker"] += 1
            if not S["any_pool"]:
                lost["in NO candidate pool (retrieval never saw it)"] += 1

    p = lambda n: f"{100 * n / tot:5.1f}%  ({n}/{tot})"
    print("Share of gold paragraphs found by each stage")
    for k, label in (("rrf20", "vector lane, first-stage top 20"), ("rrf30", "vector lane, first-stage top 30"),
                     ("tmpl_chunks", "Cypher template (+T6 cascade) paths"), ("bridge_chunks", "endpoint-bridging paths"),
                     ("ppr_chunks", "HippoRAG PPR paths"), ("graph_pool", "graph lane, any of the three"),
                     ("any_pool", "any candidate pool (vector top-20 or graph)"), ("sel_path_chunks", "top-3 selected paths"),
                     ("graph_chunks", "graph chunks kept"), ("vector_chunks", "vector chunks kept"),
                     ("final_context", "final answer context")):
        print(f"  {label:48s} {p(c[k])}")
    print("\nGold paragraphs found ONLY by one mode (not by any other candidate source)")
    for k, label in (("rrf20", "vector top-20"), ("tmpl_chunks", "template"), ("bridge_chunks", "bridging"), ("ppr_chunks", "PPR")):
        print(f"  {label:20s} {p(only[k])}")
    print("\nWhere gold paragraphs are lost")
    for k, v in lost.items():
        print(f"  {k:60s} {p(v)}")

    print("\nBy template: gold in graph pool / gold in final context / questions")
    by = defaultdict(lambda: [0, 0, 0, 0])
    for r in R:
        row = by[r["template"]]
        row[3] += 1
        for g in r["gold"]:
            row[2] += 1
            row[0] += (g in set(r["tmpl_chunks"])) or (g in set(r["bridge_chunks"])) or (g in set(r["ppr_chunks"]))
            row[1] += g in set(r["final_context"])
    for t, (gp, fc, n, nq) in sorted(by.items(), key=lambda x: str(x[0])):
        print(f"  {str(t):32s} pool {100 * gp / n:4.0f}%  final {100 * fc / n:4.0f}%  ({nq} questions)")
    print(f"\nmean resolved entities per question: {sum(r['n_resolved'] for r in R) / len(R):.1f}; "
          f"mean graph paths: {sum(r['n_paths'] for r in R) / len(R):.1f}; gap loop fired: {sum(r['gap'] for r in R)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

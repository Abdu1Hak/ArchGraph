"""Attribute ArchGraph-RAG's multi-hop retrieval misses to a pipeline stage (offline; Neo4j + saved traces).

Needs data/benchmark/v2/diag/trace_k*.jsonl (bench_v2_diag_retrieval.py) and results/r1_k*.json.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
V2 = ROOT / "data" / "benchmark" / "v2"

from neo4j import GraphDatabase  # noqa: E402

from src.config import settings  # noqa: E402


def load_traces() -> dict[str, dict]:
    out = {}
    for f in glob.glob(str(V2 / "diag" / "trace_k*.jsonl")):
        for l in Path(f).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                out[r["qid"]] = r
    return out


def load_results() -> dict[str, dict[str, dict]]:
    d: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in glob.glob(str(V2 / "results" / "r1_k*.json")):
        for sid, b in json.loads(Path(f).read_text(encoding="utf-8"))["systems"].items():
            for r in b["per_question"]:
                d[sid][r["qid"]] = r
    return d


def graph_facts() -> tuple[set[str], dict[str, set[str]]]:
    """(chunks cited as evidence by any semantic edge, chunk_id -> entity ids tagged on it via MENTIONED_IN)."""
    drv = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    cited: set[str] = set()
    ent_of: dict[str, set[str]] = defaultdict(set)
    with drv.session() as s:
        for r in s.run("MATCH (a)-[r]->(b) WHERE NOT type(r) IN ['MENTIONED_IN','IN_PAPER'] "
                       "RETURN r.source_chunk_ids AS ids"):
            cited.update(r["ids"] or [])
        for r in s.run("MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk) RETURN c.chunk_id AS c, e.entity_id AS e"):
            ent_of[r["c"]].add(r["e"])
    drv.close()
    return cited, ent_of


def main() -> int:
    tr, res = load_traces(), load_results()
    ex = set(json.loads((V2 / "excluded.json").read_text(encoding="utf-8-sig")))
    qids = [q for q in tr if q not in ex and q in res["S4_ARCHGRAPH"]]
    cited, ent_of = graph_facts()
    print(f"{len(qids)} multi-hop questions traced\n")

    # 1. Which lane supplies the gold chunks?
    where = Counter()
    gold_total = 0
    h6 = a_vec = a_graph = a_union = h3 = 0
    for q in qids:
        gold = res["S4_ARCHGRAPH"][q]["gold_chunk_ids"]
        g, v = set(tr[q]["graph_chunks"]), set(tr[q]["vector_chunks"])
        hy = res["S1_HYBRID"][q]["context_chunk_ids"]
        for c in gold:
            gold_total += 1
            where["graph only" if c in g and c not in v else "vector only" if c in v and c not in g
                  else "both lanes" if c in g and c in v else "missed"] += 1
            h6 += c in hy
            h3 += c in hy[:3]
            a_vec += c in v
            a_graph += c in g
            a_union += (c in g) or (c in v)
    pc = lambda x: f"{100 * x / gold_total:.0f}%"
    print("Gold-chunk recall (all gold chunks of multi-hop questions: %d)" % gold_total)
    print(f"  Hybrid, 6 passages        : {pc(h6)}   (first 3 only: {pc(h3)})")
    print(f"  ArchGraph vector lane (3) : {pc(a_vec)}")
    print(f"  ArchGraph graph lane  (3) : {pc(a_graph)}")
    print(f"  ArchGraph union (<=6)     : {pc(a_union)}")
    print("  where gold chunks came from:", {k: pc(v) for k, v in where.items()})

    # 2. Why were gold chunks missed? (only chunks missed by both lanes)
    miss = Counter()
    for q in qids:
        gold = res["S4_ARCHGRAPH"][q]["gold_chunk_ids"]
        union = set(tr[q]["graph_chunks"]) | set(tr[q]["vector_chunks"])
        resolved = set(tr[q]["resolved_entity_ids"])
        for c in gold:
            if c in union:
                continue
            miss["missed total"] += 1
            if c in cited:
                miss["  graph has an edge citing it"] += 1
            if ent_of.get(c, set()) & resolved:
                miss["  chunk is tagged with a question entity"] += 1
            if c in cited and ent_of.get(c, set()) & resolved:
                miss["  both (graph could have reached it)"] += 1
    print("\nGold chunks missed by both lanes:")
    for k, v in miss.items():
        print(f"  {k:48s} {v}")
    print(f"  gold chunks cited by any semantic edge (ceiling): {sum(c in cited for q in qids for c in res['S4_ARCHGRAPH'][q]['gold_chunk_ids'])}/{gold_total}")

    # 3. Router / entity-linking behaviour and pass rates
    print("\nRouting and entity linking:")
    n_ent = [len(tr[q]["resolved_entity_ids"]) for q in qids]
    print(f"  questions with 0 resolved entities: {sum(n == 0 for n in n_ent)}; mean resolved: {sum(n_ent) / len(n_ent):.1f}")
    for key, name in (("template", "template"), ("route", "route")):
        by = defaultdict(list)
        for q in qids:
            by[tr[q][key]].append(res["S4_ARCHGRAPH"][q]["strict"] >= 1)
        print(f"  pass rate by {name}: " + ", ".join(f"{k}: {sum(v)}/{len(v)}" for k, v in sorted(by.items(), key=lambda x: str(x[0]))))
    gap = defaultdict(list)
    for q in qids:
        gap[tr[q]["gap_triggered"]].append(res["S4_ARCHGRAPH"][q]["strict"] >= 1)
    print("  pass rate by gap-loop triggered: " + ", ".join(f"{k}: {sum(v)}/{len(v)}" for k, v in gap.items()))
    # 4. Where in the stack do ArchGraph failures sit?
    c = Counter()
    for q in qids:
        r = res["S4_ARCHGRAPH"][q]
        if r["strict"] >= 1:
            continue
        gold = set(r["gold_chunk_ids"])
        full = gold <= (set(tr[q]["graph_chunks"]) | set(tr[q]["vector_chunks"]))
        declined = r["refused"] or r["abstained"]
        c["failed, all gold in context, declined" if full and declined else
          "failed, all gold in context, answered but missing fact" if full else
          "failed, gold missing from context, declined" if declined else
          "failed, gold missing from context, answered"] += 1
    print("\nArchGraph failures by stage:")
    for k, v in c.most_common():
        print(f"  {k:58s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

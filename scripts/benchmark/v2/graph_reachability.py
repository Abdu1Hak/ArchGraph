"""Can the graph connect the two gold chunks of a chain question through its hidden bridge entity?

Offline (Neo4j only, no LLM calls). For every chain question (chain_dev + chain_test) it takes P1 = first gold
chunk (names the bridge) and P2 = last gold chunk (states the asked-for fact) and measures, separately:

  mention route    bridge entity -[:MENTIONED_IN]-> P1  and  bridge -[:MENTIONED_IN]-> P2
  semantic route   a semantic edge touching the bridge cites P1, and one touching the bridge cites P2
  semantic any     P1 and P2 are both cited by semantic edges whose entities are linked within 2 semantic hops
  shared mention   any entity (not only the labelled bridge) is mentioned in both P1 and P2

Also reports how many chunks mention the bridge (its "fan-out"): expansion through a rare entity is cheap, through
a common one it floods the pool.

    python -m scripts.benchmark.v2.graph_reachability            # prints the table, writes the JSON
Output: data/benchmark/v2/analysis/graph_reachability.json
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from src.stores.neo4j_store import Neo4jGraphStore

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "data" / "benchmark" / "v2"
OUT = V2 / "analysis" / "graph_reachability.json"
PLUMBING = ("IN_PAPER", "MENTIONED_IN")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_graph(g: Neo4jGraphStore):
    ents = g._read("MATCH (e:Entity) RETURN e.entity_id AS id, coalesce(e.canonical_name, e.title, e.entity_id) AS name, "
                   "coalesce(e.aliases, []) AS aliases", {})
    mentions = g._read("MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk) RETURN e.entity_id AS e, c.chunk_id AS c", {})
    edges = g._read("MATCH (s:Entity)-[r]->(t:Entity) WHERE NOT type(r) IN $p RETURN s.entity_id AS s, t.entity_id AS t, "
                    "coalesce(r.source_chunk_ids, []) AS cids", {"p": list(PLUMBING)})
    by_name = defaultdict(set)
    for e in ents:
        for n in [e["name"], *e["aliases"]]:
            if n and len(norm(n)) >= 2:
                by_name[norm(n)].add(e["id"])
    ent_chunks, chunk_ents = defaultdict(set), defaultdict(set)
    for m in mentions:
        ent_chunks[m["e"]].add(m["c"])
        chunk_ents[m["c"]].add(m["e"])
    adj = defaultdict(set)
    edge_ents_by_chunk = defaultdict(set)   # entities touched by semantic edges that cite the chunk
    for e in edges:
        adj[e["s"]].add(e["t"])
        adj[e["t"]].add(e["s"])
        for c in e["cids"]:
            edge_ents_by_chunk[c] |= {e["s"], e["t"]}
    return by_name, ent_chunks, chunk_ents, adj, edge_ents_by_chunk, len(edges), len(mentions)


def within(adj, a: set, b: set, hops: int) -> bool:
    frontier, seen = set(a), set(a)
    for _ in range(hops + 1):
        if frontier & b:
            return True
        nxt = {n for x in frontier for n in adj[x]} - seen
        seen |= nxt
        frontier = nxt
    return False


def main() -> int:
    g = Neo4jGraphStore()
    try:
        by_name, ent_chunks, chunk_ents, adj, edge_ents, n_edges, n_mentions = load_graph(g)
    finally:
        g.close()
    rows = []
    for split in ("chain_dev", "chain_test"):
        for q in json.loads((V2 / f"{split}.json").read_text(encoding="utf-8"))["questions"]:
            p1, p2 = q["gold_chunk_ids"][0], q["gold_chunk_ids"][-1]
            names = [q.get("bridge", ""), *(q.get("bridge_aliases") or [])]
            bridge = set().union(*(by_name.get(norm(n), set()) for n in names if n))
            m1 = bool(bridge & chunk_ents[p1])
            m2 = bool(bridge & chunk_ents[p2])
            s1 = bool(bridge & edge_ents[p1])
            s2 = bool(bridge & edge_ents[p2])
            shared = (chunk_ents[p1] & chunk_ents[p2]) - {e for e in chunk_ents[p1] if e.startswith("paper::")}
            fan = min((len(ent_chunks[b]) for b in bridge), default=0)
            rows.append({
                "split": split, "qid": q["id"], "bridge": q.get("bridge"), "bridge_ids": sorted(bridge),
                "bridge_in_graph": bool(bridge),
                "mention_p1": m1, "mention_p2": m2, "mention_route": m1 and m2,
                "semantic_p1": s1, "semantic_p2": s2, "semantic_route": s1 and s2,
                "p2_cited_by_any_edge": bool(edge_ents[p2]),
                "semantic_any_2hop": bool(edge_ents[p1] and edge_ents[p2] and within(adj, edge_ents[p1], edge_ents[p2], 2)),
                "shared_mention": bool(shared), "n_shared_entities": len(shared),
                "bridge_fanout_chunks": fan,
            })
    n = len(rows)

    def share(key):
        k = sum(1 for r in rows if r[key])
        return f"{k}/{n} ({100 * k / n:.0f}%)"

    summary = {
        "questions": n, "semantic_edges": n_edges, "mention_links": n_mentions,
        "bridge_in_graph": share("bridge_in_graph"),
        "bridge_mentioned_in_P1": share("mention_p1"), "bridge_mentioned_in_P2": share("mention_p2"),
        "mention_route_P1_bridge_P2": share("mention_route"),
        "semantic_route_P1_bridge_P2": share("semantic_route"),
        "P2_cited_by_any_semantic_edge": share("p2_cited_by_any_edge"),
        "semantic_any_within_2_hops": share("semantic_any_2hop"),
        "any_shared_mention_P1_P2": share("shared_mention"),
        "bridge_fanout_median_chunks": sorted(r["bridge_fanout_chunks"] for r in rows if r["bridge_in_graph"])[
            len([r for r in rows if r["bridge_in_graph"]]) // 2] if any(r["bridge_in_graph"] for r in rows) else None,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    for k, v in summary.items():
        print(f"{k:34s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

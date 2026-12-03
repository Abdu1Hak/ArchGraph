"""Offline candidate-pool analysis for chain questions (no LLM calls; query embeddings come from the cache).

Answers three questions without rerunning the pipeline:
  1. Window: does the answer-bearing phrase of each gold chunk fall inside the first N characters the Gemini
     reranker sees (`max_passage_chars`, 700 in the frozen config)?
  2. Vector pool: how many gold chunks are in the first-stage hybrid (RRF) top 20 of the raw question?
  3. Mention expansion: starting from seed passages, how often does expansion through shared entity mentions
     (src/retrieval/mention_expansion.py) put the missing P2 chunk into the pool, and at what pool cost?

Seeds: `rrf` = RRF top 6 of the raw question (both splits); `ct_r1` = the passages ArchGraph-RAG actually put in
its prompt in run ct_r1 (chain_test only).

    python -m scripts.benchmark.v2.pool_analysis
Output: data/benchmark/v2/analysis/pool_analysis.json
"""
from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

import psycopg

from src.config import settings
from src.retrieval.mention_expansion import MentionExpander
from src.stores.embedders import GeminiEmbedder
from src.stores.neo4j_store import Neo4jGraphStore
from src.stores.pgvector_store import PgVectorStore

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "data" / "benchmark" / "v2"
OUT = V2 / "analysis" / "pool_analysis.json"


def first_pos(text: str, phrases: list[str]) -> int | None:
    low = text.lower()
    hits = [low.find(p.lower()) for p in phrases if p and low.find(p.lower()) >= 0]
    return min(hits) if hits else None


def ct_r1_seeds() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in glob.glob(str(V2 / "results" / "ct_r1_k*.json")):
        for r in json.loads(Path(f).read_text(encoding="utf-8"))["systems"]["S4_ARCHGRAPH"]["per_question"]:
            out[r["qid"]] = r.get("passage_chunk_ids") or r["context_chunk_ids"][: len(r["passage_papers"])]
    return out


def main() -> int:
    settings.reload()
    graph = Neo4jGraphStore()
    vectors = PgVectorStore(connection=psycopg.connect(settings.postgres_dsn), embedder=GeminiEmbedder())
    exp = MentionExpander(graph)
    seeds_r1 = ct_r1_seeds()
    rows = []
    try:
        for split in ("chain_dev", "chain_test"):
            for q in json.loads((V2 / f"{split}.json").read_text(encoding="utf-8"))["questions"]:
                gold = q["gold_chunk_ids"]
                p2 = gold[-1]
                texts = {c.chunk_id: c.context_prefixed_text for c in vectors.fetch_chunks_by_ids(gold)}
                window = []
                for f in q["required_facts"]:
                    for cid in f.get("chunk_ids") or []:
                        if cid in texts:
                            window.append({"chunk": cid, "pos": first_pos(texts[cid], f["accept"]), "len": len(texts[cid])})
                rrf = [c.chunk_id for c in vectors.search_hybrid_rrf(q["question"], top_k=20)]
                row = {"split": split, "qid": q["id"], "gold": gold, "window": window,
                       "gold_in_rrf20": sum(g in rrf for g in gold), "p2_in_rrf20": p2 in rrf,
                       "p2_rrf_rank": rrf.index(p2) + 1 if p2 in rrf else None}
                for name, seeds in (("rrf", rrf[:6]), ("ct_r1", seeds_r1.get(q["id"]))):
                    if not seeds:
                        continue
                    cands = exp.expand(seeds, question=q["question"], exclude=set(seeds), limit=30)
                    ids = [c.chunk_id for c in cands]
                    row[f"exp_{name}"] = {
                        "p1_in_seeds": gold[0] in seeds, "p2_in_seeds": p2 in seeds,
                        "p2_rank": ids.index(p2) + 1 if p2 in ids else None, "n": len(ids),
                        "via": next((c.via for c in cands if c.chunk_id == p2), None),
                    }
                rows.append(row)
    finally:
        graph.close()
        vectors.close() if hasattr(vectors, "close") else None

    n = len(rows)
    win = [w for r in rows for w in r["window"]]
    found = [w for w in win if w["pos"] is not None]
    summary = {
        "questions": n,
        "fact_spans_located": f"{len(found)}/{len(win)}",
        "span_starts_within_480_chars": f"{sum(w['pos'] < 480 for w in found)}/{len(found)}",
        "span_starts_within_700_chars": f"{sum(w['pos'] < 700 for w in found)}/{len(found)}",
        "span_starts_within_1200_chars": f"{sum(w['pos'] < 1200 for w in found)}/{len(found)}",
        "gold_chunk_median_chars": statistics.median(w["len"] for w in win) if win else None,
        "gold_in_rrf_top20": f"{sum(r['gold_in_rrf20'] for r in rows)}/{sum(len(r['gold']) for r in rows)}",
        "p2_in_rrf_top20": f"{sum(r['p2_in_rrf20'] for r in rows)}/{n}",
    }
    for name in ("rrf", "ct_r1"):
        sub = [r[f"exp_{name}"] for r in rows if f"exp_{name}" in r]
        miss = [s for s in sub if not s["p2_in_seeds"]]
        summary[f"{name}: questions"] = len(sub)
        summary[f"{name}: P1 in seeds"] = f"{sum(s['p1_in_seeds'] for s in sub)}/{len(sub)}"
        summary[f"{name}: P2 already in seeds"] = f"{len(sub) - len(miss)}/{len(sub)}"
        for k in (5, 10, 15, 30):
            summary[f"{name}: missing P2 recovered in top {k}"] = (
                f"{sum(1 for s in miss if s['p2_rank'] and s['p2_rank'] <= k)}/{len(miss)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    for k, v in summary.items():
        print(f"{k:45s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

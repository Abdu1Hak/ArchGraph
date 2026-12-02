"""Audit which retrieval mode finds the gold paragraphs (template / bridging / PPR / vector) and where they are lost.

For every multi-hop question, runs ArchGraph-RAG retrieval only (router + vector lane + graph lane, no answer
generation) with the improved configuration, and records, per stage, the set of chunk ids available:
  tmpl_chunks    chunks cited by the paths of the primary Cypher template (+ its T6 cascade)
  bridge_chunks  chunks cited by paths ADDED by goal-directed endpoint bridging
  ppr_chunks     chunks cited by paths ADDED by HippoRAG PPR (pass 1 and the gap pass)
  sel_path_chunks chunks cited by the top-3 selected paths
  graph_chunks / vector_chunks / final_context   what survived into the answer prompt
  rrf20 / rrf30  first-stage hybrid candidates for the raw question (the ceiling for the vector lane)

Work is shared through claim files, so every API key works until its daily quota runs out and the other keys
pick up the remaining questions. Rerun the same command to resume.

    python scripts/bench_v2_audit.py --key-index 0
Output: data/benchmark/v2/audit/rec_k{idx}.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT))

import benchmark_live_4way as bl  # noqa: E402
from bench_v2_noctx_filter import load_keys  # noqa: E402
from src.config import settings  # noqa: E402
from src.generation.synthesizer import assemble_context  # noqa: E402
from src.ingestion.rate_limiter import AllModelsExhaustedError, set_governor  # noqa: E402

V2 = ROOT / "data" / "benchmark" / "v2"
OUT = V2 / "audit"


def chunks_of(paths) -> set[str]:
    return {c for p in (paths or []) for h in p for c in (h.get("source_chunk_ids") or [])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-index", type=int, required=True)
    ap.add_argument("--queue", choices=["devtest", "chain"], default="devtest")
    args = ap.parse_args()
    global OUT
    if args.queue == "chain":
        OUT = V2 / "audit_chain"
    settings.reload()
    set_governor(None)
    excluded = set(json.loads((V2 / "excluded.json").read_text(encoding="utf-8-sig")))
    dev = json.loads((V2 / "dev_set.json").read_text(encoding="utf-8"))["questions"]
    test = [q for q in json.loads((V2 / "test_set.json").read_text(encoding="utf-8"))["questions"]
            if q["bucket"] == "A" and q["id"] not in excluded]
    queue = dev + test                      # dev first
    if args.queue == "chain":
        queue = json.loads((V2 / "chain_set.json").read_text(encoding="utf-8"))["questions"]
        dev, test = [], queue
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "claims").mkdir(exist_ok=True)
    done = set()
    for f in glob.glob(str(OUT / "rec_k*.jsonl")):
        done |= {json.loads(l)["qid"] for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()}

    svc = bl.RagService.live()
    settings.gemini_api_key = load_keys()[args.key_index]
    settings.fallback_model_1, settings.fallback_model_2, settings.fallback_model_3 = settings.generation_model, "", ""
    client = bl._make_timeout_client(timeout_s=35.0, max_retries=2)
    eng, vec = svc.engine, svc.corpus.vectors
    rr = getattr(vec, "default_reranker", None)
    for obj in (eng.router.llm, vec.embedder, getattr(eng, "reranker", None), rr):
        if obj is not None and hasattr(obj, "_client"):
            obj._client = client
    rr.max_candidates, rr.max_passage_chars = 30, 700
    eng.unified_rerank, eng.vector_candidate_k, eng.vector_use_question = True, 20, True

    audit: dict = {}
    o_run, o_bridge, o_ppr = eng._run_templates_traced, eng._bridge_to_vector_endpoints_traced, eng._expand_with_ppr_traced

    def run(*a, **k):
        out = o_run(*a, **k)
        tr = out[0]
        audit["tmpl_chunks"] = chunks_of(tr.paths) if tr else set()
        return out

    def bridge(d, result, vchunks, *a, **k):
        before = chunks_of(result.paths)
        out = o_bridge(d, result, vchunks, *a, **k)
        audit["bridge_chunks"] = audit.get("bridge_chunks", set()) | (chunks_of(result.paths) - before)
        return out

    def ppr(d, result, vchunks, *a, **k):
        before = chunks_of(result.paths)
        out = o_ppr(d, result, vchunks, *a, **k)
        audit["ppr_chunks"] = audit.get("ppr_chunks", set()) | (chunks_of(result.paths) - before)
        return out

    eng._run_templates_traced, eng._bridge_to_vector_endpoints_traced, eng._expand_with_ppr_traced = run, bridge, ppr

    path = OUT / f"rec_k{args.key_index}.jsonl"
    fails = 0
    with path.open("a", encoding="utf-8") as fh:
        for q in queue:
            qid = q["id"]
            if qid in done:
                continue
            claim = OUT / "claims" / f"{qid}.lock"
            try:
                os.close(os.open(str(claim), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
            audit.clear()
            try:
                res = eng.retrieve(q["question"], graph_top_k=8, vector_top_k=6)
                ctx = assemble_context(q["question"], res)
                rrf = [c.chunk_id for c in vec.search_hybrid_rrf(q["question"], top_k=30)]
                tr = res.template_result
                rec = {
                    "qid": qid, "set": "dev" if q in dev else "test", "gold": q["gold_chunk_ids"],
                    "route": res.decision.route.value,
                    "template": res.decision.cypher_template_id.value if res.decision.cypher_template_id else None,
                    "n_resolved": len(res.decision.resolved_entity_ids),
                    "n_paths": len(tr.paths) if tr else 0,
                    "tmpl_chunks": sorted(audit.get("tmpl_chunks", set())),
                    "bridge_chunks": sorted(audit.get("bridge_chunks", set())),
                    "ppr_chunks": sorted(audit.get("ppr_chunks", set())),
                    "sel_path_chunks": sorted(chunks_of(tr.paths[:3])) if tr else [],
                    "graph_chunks": [c.chunk_id for c in res.supporting_chunks],
                    "vector_chunks": [c.chunk_id for c in res.vector_chunks],
                    "final_context": [p.chunk.chunk_id for p in ctx.passages],
                    "rrf20": rrf[:20], "rrf30": rrf,
                    "gap": bool(res.evidence_gap_triggered),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                fails = 0
                g = set(q["gold_chunk_ids"])
                print(f"{qid} gold {len(g & set(rec['final_context']))}/{len(g)} final | pool tmpl {len(g & set(rec['tmpl_chunks']))} "
                      f"bridge {len(g & set(rec['bridge_chunks']))} ppr {len(g & set(rec['ppr_chunks']))} rrf20 {len(g & set(rec['rrf20']))}", flush=True)
            except AllModelsExhaustedError:
                claim.unlink(missing_ok=True)
                print("!!! daily quota exhausted for this key; other keys continue; rerun later to resume", flush=True)
                break
            except Exception as exc:  # noqa: BLE001
                claim.unlink(missing_ok=True)
                fails += 1
                print(f"ERROR {qid}: {str(exc)[:160]}", flush=True)
                if fails >= 3:
                    break
    bl._close_service(svc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

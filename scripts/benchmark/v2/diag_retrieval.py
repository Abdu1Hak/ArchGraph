"""Retrieval-only trace of ArchGraph-RAG on benchmark v2 multi-hop questions (no answer generation).

Saves, per question: resolved entities, route/template, which chunks each lane returned and the final
context (as the answer prompt would see it), so retrieval misses can be attributed to a stage.
Optional retrieval changes (all off by default = the configuration that produced run r1):
    --unified           score graph + vector candidates together, keep best 6
    --rerank-depth N    reranker max candidates (default 8)       --rerank-chars N  chars per passage (480)
    --candidate-k N     first-stage RRF depth for the vector lane (default: engine default)
    --vector-k N        reranked vector chunks per lane (default 3)

    python -m scripts.benchmark.v2.diag_retrieval --key-index 0 --of 5 --set dev_set.json --tag dev_base
Output: data/benchmark/v2/diag/{tag}_k{idx}.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

from src.evaluation import live_eval as le
from src.api.main import RagService
from src.evaluation.api_keys import load_keys
from src.config import settings
from src.generation.synthesizer import assemble_context
from src.ingestion.rate_limiter import set_governor

OUT = ROOT / "data" / "benchmark" / "v2" / "diag"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-index", type=int, required=True)
    ap.add_argument("--of", type=int, default=5)
    ap.add_argument("--set", default="test_set.json")
    ap.add_argument("--tag", default="trace")
    ap.add_argument("--unified", action="store_true")
    ap.add_argument("--rerank-depth", type=int, default=8)
    ap.add_argument("--rerank-chars", type=int, default=480)
    ap.add_argument("--candidate-k", type=int, default=None)
    ap.add_argument("--vector-k", type=int, default=3)
    ap.add_argument("--graph-k", type=int, default=3)
    ap.add_argument("--selector", action="store_true", help="final passages chosen by the coverage selector (graph paths as hints for ArchGraph)")
    ap.add_argument("--path-pool", action="store_true", help="add all chunks cited by the top-3 graph paths to the final pool")
    ap.add_argument("--bridge", action="store_true", help="second retrieval pass driven by the bridge resolver (1 extra LLM call)")
    ap.add_argument("--bridge-slots", type=int, default=2)
    ap.add_argument("--raw-question", action="store_true", help="vector lane searches the raw question, not the router rewrite")
    ap.add_argument("--hybrid", action="store_true", help="trace the Hybrid RAG baseline instead (top 6, uses --candidate-k)")
    ap.add_argument("--pool", action="store_true", help="ArchGraph: final rerank over the full vector top 20 + graph lane (pool_rerank)")
    ap.add_argument("--expand", action="store_true", help="ArchGraph: add mention-link expansion candidates to the pool (needs --pool)")
    ap.add_argument("--bridge-rerank", action="store_true", help="bridge step reranks its hits against the missing fact instead of reserving slots")
    ap.add_argument("--second-pass", action="store_true", help="Hybrid: equal-budget pseudo-relevance second search + rerank")
    ap.add_argument("--rerank-prompt", choices=["v1", "v2"], default="v1", help="v2 = multi-part / hidden-hop aware reranker prompt (all systems)")
    ap.add_argument("--use-key", type=int, default=None, help="API key index to use (default: --key-index)")
    ap.add_argument("--replay-router", action="store_true", help="reuse logged router decisions (router_replay.py)")
    args = ap.parse_args()
    settings.reload()
    set_governor(None)
    qs = json.loads((ROOT / "data" / "benchmark" / "v2" / args.set).read_text(encoding="utf-8"))["questions"]
    qs = [q for q in qs if q["bucket"] == "A"][args.key_index::args.of]
    svc = RagService.live()
    settings.gemini_api_key = load_keys()[args.key_index if args.use_key is None else args.use_key]
    settings.fallback_model_1, settings.fallback_model_2, settings.fallback_model_3 = settings.generation_model, '', ''  # no silent model switch
    client = le.make_timeout_client(timeout_s=35.0, max_retries=2)
    rr = getattr(svc.corpus.vectors, "default_reranker", None)
    for obj in (svc.engine.router.llm, svc.corpus.vectors.embedder, getattr(svc.engine, "reranker", None), rr):
        if obj is not None and hasattr(obj, "_client"):
            obj._client = client
    if rr is not None:
        rr.max_candidates = args.rerank_depth
        rr.max_passage_chars = args.rerank_chars
        rr.prompt_version = args.rerank_prompt
    svc.engine.unified_rerank = args.unified
    svc.engine.vector_candidate_k = args.candidate_k
    svc.engine.vector_use_question = args.raw_question
    svc.engine.path_pool = args.path_pool
    svc.engine.pool_rerank = args.pool
    if args.replay_router:
        from scripts.benchmark.v2 import router_replay
        print(f"router replay: {router_replay.install(svc.engine.router)}", flush=True)
    svc.engine.bridge_rerank = args.bridge_rerank
    if args.expand:
        from src.retrieval.mention_expansion import MentionExpander
        svc.engine.mention_expander = MentionExpander(svc.corpus.graph)
    resolver = None
    if args.bridge:
        from src.retrieval.bridge_resolver import BridgeResolver
        resolver = BridgeResolver(client=client)
        if not args.hybrid:
            svc.engine.bridge_resolver, svc.engine.bridge_slots = resolver, args.bridge_slots
    selector = None
    if args.selector:
        from src.retrieval.evidence_selector import CoverageSelector
        selector = CoverageSelector(client=client, max_candidates=30, max_passage_chars=args.rerank_chars)
        if not args.hybrid:
            svc.engine.coverage_selector = selector
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.tag}_k{args.key_index}.jsonl"
    done = {json.loads(l)["qid"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()} if path.exists() else set()
    try:
        with path.open("a", encoding="utf-8") as fh:
            for n, q in enumerate(qs, 1):
                if q["id"] in done:
                    continue
                if args.hybrid:
                    if selector is not None:   # Hybrid RAG + the same selector, no graph hints
                        cands = svc.corpus.vectors.search_hybrid_rrf(q["question"], top_k=args.candidate_k or 20)
                        pick, _ = selector.select(q["question"], [c.context_prefixed_text for c in cands], k=6)
                        ids = [cands[i].chunk_id for i in pick]
                    else:
                        from src.evaluation.competitor_baselines import LiveHybridVectorBaseline
                        hyb = LiveHybridVectorBaseline(svc.corpus.vectors, None, reranker=rr, top_k=6,
                                                       candidate_k=args.candidate_k or 15, second_pass=args.second_pass)
                        hits = hyb.retrieve_hits(q["question"])
                        ids = [h.chunk_id for h in hits]
                    btrace = {}
                    if resolver is not None:   # Hybrid RAG + the identical bridge step, no graph entity hints
                        qs, bt = resolver.resolve(q["question"], [h2.context_prefixed_text for h2 in hits[:6]], [])
                        btrace = {"bridge_resolver": bt}
                        if qs:
                            keep = ids[: 6 - args.bridge_slots]
                            lists = [[c.chunk_id for c in svc.corpus.vectors.search_hybrid_rrf(qq, top_k=8) if c.chunk_id not in keep] for qq in qs]
                            extra = []
                            for rk in range(8):
                                for lst in lists:
                                    if rk < len(lst) and lst[rk] not in extra and len(extra) < args.bridge_slots:
                                        extra.append(lst[rk])
                            ids = keep + extra
                    fh.write(json.dumps({"qid": q["id"], "gold_chunk_ids": q["gold_chunk_ids"], "final_context": ids, "pipeline_trace": btrace}) + "\n")
                    fh.flush()
                    print(f"[{n}/{len(qs)}] {q[chr(105)+chr(100)]} hybrid gold {len(set(q[chr(103)+chr(111)+chr(108)+chr(100)+chr(95)+chr(99)+chr(104)+chr(117)+chr(110)+chr(107)+chr(95)+chr(105)+chr(100)+chr(115)]) & set(ids))}", flush=True)
                    continue
                res = svc.engine.retrieve(q["question"], graph_top_k=args.graph_k, vector_top_k=args.vector_k)
                d = res.decision
                ctx = assemble_context(q["question"], res)
                rec = {
                    "qid": q["id"], "route": d.route.value,
                    "template": d.cypher_template_id.value if d.cypher_template_id else None,
                    "resolved_entity_ids": list(d.resolved_entity_ids),
                    "graph_chunks": [c.chunk_id for c in res.supporting_chunks],
                    "vector_chunks": [c.chunk_id for c in res.vector_chunks],
                    "final_context": [p.chunk.chunk_id for p in ctx.passages],
                    "gold_chunk_ids": q["gold_chunk_ids"], "hop_quality": q.get("hop_quality"),
                    "gap_triggered": bool(res.evidence_gap_triggered),
                    "pipeline_trace": res.pipeline_trace,
                }
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                fh.flush()
                gold = set(q["gold_chunk_ids"])
                print(f"[{n}/{len(qs)}] {q['id']} gold {len(gold & set(rec['final_context']))}/{len(gold)} in final context", flush=True)
    finally:
        le.close_service(svc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

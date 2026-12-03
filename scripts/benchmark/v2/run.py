"""Benchmark v2 runner: 3 systems on the frozen test set, one process per API key.

Systems: S1_HYBRID (hybrid RAG, k=6), S2_HIPPORAG2, S4_ARCHGRAPH. Process k of N runs questions[k::N]
with API key k, so N keys give N times the free-tier throughput. Results checkpoint after every
(system, question) and the run resumes where it stopped.

Reuses the per-question grading and summary code of scripts/benchmark/live_4way.py unchanged.

Usage:
    python -m scripts.benchmark.v2.run --key-index 0 --of 5 --tag r1
    python -m scripts.benchmark.v2.run --key-index 0 --of 5 --tag r2 --bucket A       # second repetition
Launch all shards at once with scripts/benchmark/v2/launch.ps1.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]

from src.evaluation import live_eval as le
from src.evaluation.competitor_baselines import ArchGraphLiveAdapter
from src.stores.reranker import GeminiApiReranker
from src.evaluation.competitor_baselines import HippoRAG2Baseline
from src.evaluation.competitor_baselines import LiveHybridVectorBaseline
from src.api.main import RagService
from src.evaluation.api_keys import load_keys
from src.config import settings
from src.ingestion.rate_limiter import AllModelsExhaustedError, get_governor, set_governor
from src.usage import summarize_usage, usage_scope

TEST_SET = ROOT / "data" / "benchmark" / "v2" / "test_set.json"
OUT_DIR = ROOT / "data" / "benchmark" / "v2" / "results"
DEFAULT_SYSTEMS = ("S1_HYBRID", "S2_HIPPORAG2", "S4_ARCHGRAPH")


def to_legacy(q: dict) -> dict:
    """Map a v2 question onto the field names `_evaluate_one` expects."""
    return {
        "id": q["id"], "source_qbank_id": q["id"], "question": q["question"],
        "stratum": q["shape"], "hop_count": 0, "answerable": bool(q["answerable"]),
        "required_papers": sorted({c.split("::")[0] for c in q["gold_chunk_ids"]}),
        "concept_groups": [f["accept"] for f in q["required_facts"]],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-index", type=int, required=True)
    ap.add_argument("--of", type=int, default=5)
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--bucket", choices=["A", "B", "C"], help="Only questions of this bucket (repetition 2 uses A)")
    ap.add_argument("--systems", nargs="*", default=list(DEFAULT_SYSTEMS))
    ap.add_argument("--set", default="test_set.json", help="question file under data/benchmark/v2 (test_set.json, dev_set.json, ...)")
    # Improved retrieval configuration (all off/default = the configuration that produced run r1)
    ap.add_argument("--unified", action="store_true", help="ArchGraph: score graph + vector candidates together")
    ap.add_argument("--raw-question", action="store_true", help="ArchGraph: vector lane searches the raw question")
    ap.add_argument("--rerank-depth", type=int, default=8, help="reranker max candidates (shared by Hybrid and ArchGraph)")
    ap.add_argument("--rerank-chars", type=int, default=480, help="characters per passage seen by the reranker")
    ap.add_argument("--candidate-k", type=int, default=None, help="first-stage RRF depth (Hybrid default 15)")
    ap.add_argument("--vector-k", type=int, default=3)
    ap.add_argument("--graph-k", type=int, default=3)
    ap.add_argument("--answer-prompt", choices=["v1", "v2"], default="v1", help="v2 = answer each part separately (all systems)")
    args = ap.parse_args()

    # Faithfulness judging is not part of the v2 report; skip it to save time.
    le.evaluate_faithfulness = lambda *a, **k: SimpleNamespace(faithfulness_score=None)

    keys = load_keys()
    key = keys[args.key_index]
    settings.reload()
    set_governor(None)
    questions = json.loads((TEST_SET.parent / args.set).read_text(encoding="utf-8"))["questions"]
    if args.bucket:
        questions = [q for q in questions if q["bucket"] == args.bucket]
    mine = questions[args.key_index::args.of]

    svc = RagService.live()          # reloads .env (key 1) ...
    settings.gemini_api_key = key       # ... so override the key after the service exists
    # Never fall back to another model when a key hits its daily quota: fail instead, so every answer in a run
    # comes from the same model.
    settings.fallback_model_1, settings.fallback_model_2, settings.fallback_model_3 = settings.generation_model, '', ''
    client = le.make_timeout_client(timeout_s=35.0, max_retries=2)
    for obj in (svc.engine.router.llm, svc.synthesizer.generator, svc.corpus.vectors.embedder,
                getattr(svc.engine, "reranker", None), getattr(svc.corpus.vectors, "default_reranker", None)):
        if obj is not None and hasattr(obj, "_client"):
            obj._client = client

    reranker = GeminiApiReranker(client=client, max_candidates=args.rerank_depth, max_passage_chars=args.rerank_chars)
    shared_rr = getattr(svc.corpus.vectors, "default_reranker", None)
    if shared_rr is not None:
        shared_rr.max_candidates, shared_rr.max_passage_chars = args.rerank_depth, args.rerank_chars
    svc.engine.unified_rerank, svc.engine.vector_use_question = args.unified, args.raw_question
    svc.engine.vector_candidate_k = args.candidate_k
    if args.answer_prompt == "v2":
        from src.generation import synthesizer as _syn
        _syn.GENERATION_SYSTEM_PROMPT = _syn.GENERATION_SYSTEM_PROMPT_V2   # read at call time by every system
    adapters = {
        "S1_HYBRID": LiveHybridVectorBaseline(svc.corpus.vectors, svc.synthesizer.generator, reranker=reranker,
                                                 top_k=6, candidate_k=args.candidate_k or 15),
        "S2_HIPPORAG2": HippoRAG2Baseline(svc.corpus.graph, svc.corpus.vectors, svc.synthesizer.generator,
                                             top_k=6, client=client),
        "S4_ARCHGRAPH": ArchGraphLiveAdapter(svc, graph_top_k=args.graph_k, vector_top_k=args.vector_k),
    }
    out = OUT_DIR / f"{args.tag}_k{args.key_index}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {
        "benchmark": "benchmark_v2", "tag": args.tag, "config": {k: v for k, v in vars(args).items() if k not in ("key_index", "of")}, "key_index": args.key_index, "of": args.of,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_config": {"router": settings.router_model, "generator": settings.generation_model,
                         "embedding": settings.embedding_model},
        "systems": {}}
    try:
        for sid in args.systems:
            ad = adapters[sid]
            blk = payload["systems"].setdefault(sid, {"label": ad.label, "per_question": []})
            done = {r["qid"]: r for r in blk["per_question"]}
            recs = list(blk["per_question"])
            print(f">>> key {args.key_index + 1} {sid}: {len(mine)} questions ({len(done)} done)", flush=True)
            for n, q in enumerate(mine, 1):
                if q["id"] in done:
                    continue
                lq = to_legacy(q)
                gov = get_governor()
                w0 = gov.total_wait_s
                with usage_scope() as meter:
                    t0 = time.perf_counter()
                    try:
                        res, ans = ad.run(q["question"])
                    except AllModelsExhaustedError:
                        print("!!! daily quota exhausted for this key; rerun the same command later to resume", flush=True)
                        raise
                    wall = time.perf_counter() - t0
                usage = summarize_usage(meter, router_name=getattr(res.decision, "router_model", "none"),
                                        generator_name=svc.synthesizer.generator.name,
                                        embedding_name=getattr(svc.corpus.vectors.embedder, "name", "gemini-embedding-001")
                                        ).model_dump()
                usage["rate_limit_wait_s"] = round(max(float(usage.get("rate_limit_wait_s", 0.0) or 0.0),
                                                       max(0.0, gov.total_wait_s - w0)), 3)
                rec = le.evaluate_one(lq, res, ans, usage, wall, svc.corpus.vectors)
                _ctx = ans.context
                rec.update({"bucket": q["bucket"], "shape": q["shape"], "hop_quality": q.get("hop_quality", "n/a"),
                            "gold_chunk_ids": q["gold_chunk_ids"],
                            # `context_chunk_ids` also lists chunks that only graph FACTS cite (their text is not in the
                            # prompt). These two fields separate what the generator can actually read.
                            "passage_chunk_ids": [p.chunk.chunk_id for p in (_ctx.passages if _ctx else [])],
                            "fact_chunk_ids": sorted({c for f in (_ctx.facts if _ctx else []) for c in f.chunk_ids})})
                recs.append(rec)
                blk["per_question"] = recs
                payload["updated_at"] = datetime.now(timezone.utc).isoformat()
                le.save_checkpoint(out, payload)
                print(f"  {sid:12s} [{n}/{len(mine)}] {q['id']:10s} strict={int(rec['strict'])} "
                      f"calls={rec['llm_calls']} active={rec['active_latency_s']:.1f}s", flush=True)
    finally:
        le.close_service(svc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

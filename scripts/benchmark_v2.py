"""Benchmark v2 runner: 3 systems on the frozen test set, one process per API key.

Systems: S1_HYBRID (hybrid RAG, k=6), S2_HIPPORAG2, S4_ARCHGRAPH. Process k of N runs questions[k::N]
with API key k, so N keys give N times the free-tier throughput. Results checkpoint after every
(system, question) and the run resumes where it stopped.

Reuses the per-question grading and summary code of scripts/benchmark_live_4way.py unchanged.

Usage:
    python scripts/benchmark_v2.py --key-index 0 --of 5 --tag r1
    python scripts/benchmark_v2.py --key-index 0 --of 5 --tag r2 --bucket A       # second repetition
Launch all shards at once with scripts/bench_v2_launch.ps1.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT))

import benchmark_live_4way as bl  # noqa: E402
from bench_v2_noctx_filter import load_keys  # noqa: E402
from src.config import settings  # noqa: E402
from src.ingestion.rate_limiter import AllModelsExhaustedError, get_governor, set_governor  # noqa: E402
from src.usage import summarize_usage, usage_scope  # noqa: E402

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
    args = ap.parse_args()

    # Faithfulness judging is not part of the v2 report; skip it to save time.
    bl.evaluate_faithfulness = lambda *a, **k: SimpleNamespace(faithfulness_score=None)

    keys = load_keys()
    key = keys[args.key_index]
    settings.reload()
    set_governor(None)
    questions = json.loads(TEST_SET.read_text(encoding="utf-8"))["questions"]
    if args.bucket:
        questions = [q for q in questions if q["bucket"] == args.bucket]
    mine = questions[args.key_index::args.of]

    svc = bl.RagService.live()          # reloads .env (key 1) ...
    settings.gemini_api_key = key       # ... so override the key after the service exists
    # Never fall back to another model when a key hits its daily quota: fail instead, so every answer in a run
    # comes from the same model.
    settings.fallback_model_1, settings.fallback_model_2, settings.fallback_model_3 = settings.generation_model, '', ''
    client = bl._make_timeout_client(timeout_s=35.0, max_retries=2)
    for obj in (svc.engine.router.llm, svc.synthesizer.generator, svc.corpus.vectors.embedder,
                getattr(svc.engine, "reranker", None), getattr(svc.corpus.vectors, "default_reranker", None)):
        if obj is not None and hasattr(obj, "_client"):
            obj._client = client

    reranker = bl.GeminiApiReranker(client=client)
    adapters = {
        "S1_HYBRID": bl.LiveHybridVectorBaseline(svc.corpus.vectors, svc.synthesizer.generator, reranker=reranker,
                                                 top_k=6, candidate_k=15),
        "S2_HIPPORAG2": bl.HippoRAG2Baseline(svc.corpus.graph, svc.corpus.vectors, svc.synthesizer.generator,
                                             top_k=6, client=client),
        "S4_ARCHGRAPH": bl.ArchGraphLiveAdapter(svc, graph_top_k=3, vector_top_k=3),
    }
    out = OUT_DIR / f"{args.tag}_k{args.key_index}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {
        "benchmark": "benchmark_v2", "tag": args.tag, "key_index": args.key_index, "of": args.of,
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
                rec = bl._evaluate_one(lq, res, ans, usage, wall, svc.corpus.vectors)
                rec.update({"bucket": q["bucket"], "shape": q["shape"], "hop_quality": q.get("hop_quality", "n/a"),
                            "gold_chunk_ids": q["gold_chunk_ids"]})
                recs.append(rec)
                blk["per_question"] = recs
                payload["updated_at"] = datetime.now(timezone.utc).isoformat()
                bl._save_checkpoint(out, payload)
                print(f"  {sid:12s} [{n}/{len(mine)}] {q['id']:10s} strict={int(rec['strict'])} "
                      f"calls={rec['llm_calls']} active={rec['active_latency_s']:.1f}s", flush=True)
    finally:
        bl._close_service(svc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

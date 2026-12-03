"""Live 4-Way Modern RAG Benchmark Runner (35-Paper Neo4j + pgvector + Gemini).

Compares four systems under identical corpus, embedder, generator, `max_passages=6` budget,
and 4-rung Citation Gate:
  S1_HYBRID    - Dense HNSW + PostgreSQL BM25 RRF + GeminiApiReranker (`top_k=6`)
  S2_HIPPORAG2 - Dual-Node Entity+Passage PPR (`alpha=0.5`, `passage_weight=0.05`) + Recognition Memory
  S3_REACT     - ReAct Iterative Tool-Calling Graph-RAG (`max_steps=5`)
  S4_ARCHGRAPH - ArchGraph-RAG (Agent Router + Cypher T1-T6 + Endpoint Bridging + PPR + 2-Turn Gap Loop)

Results checkpoint after every `(system, qid)` to `data/benchmark/legacy/live_35p_results.json` so
runs are safely resumable under free-tier Gemini pacing.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]

from src.api.main import RagService
from src.config import settings
from src.evaluation.benchmark_runner import groups_satisfied
from src.evaluation.competitor_baselines import (
    ArchGraphLiveAdapter,
    HippoRAG2Baseline,
    LiveHybridVectorBaseline,
    ReActAgenticGraphRAG,
)
from src.ingestion.rate_limiter import AllModelsExhaustedError, get_governor
from src.stores.reranker import GeminiApiReranker
from src.evaluation.live_eval import (
    clean_for_grading, close_service, evaluate_one, make_timeout_client, save_checkpoint, summarize_system,
)
from src.usage import summarize_usage, usage_scope

DEFAULT_EVAL_PATH = ROOT / "data" / "benchmark" / "legacy" / "live_35p_eval_24.json"
DEFAULT_OUT_PATH = ROOT / "data" / "benchmark" / "legacy" / "live_35p_results.json"






















def _print_report(payload: Dict[str, Any]) -> None:
    systems = payload.get("systems", {})
    if not systems:
        return
    print("\n=== LIVE 4-WAY BENCHMARK SUMMARY ===")
    hdr = (
        f"{'System':38s} | {'All':>5s} | {'Ans':>5s} | {'1H':>5s} | {'2H':>5s} | {'3H':>5s} | "
        f"{'Brg':>5s} | {'Agg':>5s} | {'OOS':>5s} | {'PRec':>5s} | {'CPrc':>5s} | {'Faith':>5s} | "
        f"{'FRR':>5s} | {'p50(s)':>6s} | {'Calls':>5s} | {'Tok':>6s} | {'$/1K':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for key, block in systems.items():
        s = block.get("summary") or {}
        bs = s.get("strict_by_stratum") or {}
        print(
            f"{block['label'][:38]:38s} | "
            f"{s.get('strict_overall', 0):4.1f}% | {s.get('strict_answerable', 0):4.1f}% | "
            f"{bs.get('single_hop', 0):4.1f}% | {bs.get('two_hop_frontier', 0):4.1f}% | "
            f"{bs.get('three_hop_cross_pillar', 0):4.1f}% | {bs.get('implicit_bridge', 0):4.1f}% | "
            f"{bs.get('aggregation_caveat', 0):4.1f}% | {bs.get('out_of_scope', 0):4.1f}% | "
            f"{s.get('paper_recall_at_6', 0):4.1f}% | {s.get('context_precision', 0):4.1f}% | "
            f"{s.get('faithfulness_answerable', 0):4.1f}% | {s.get('false_refusal_rate', 0):4.1f}% | "
            f"{s.get('active_latency_p50_s', 0):6.2f} | {s.get('avg_llm_calls', 0):5.2f} | "
            f"{int(round(s.get('avg_total_tokens', 0))):6d} | ${s.get('projected_usd_per_1k_queries', 0):5.2f}"
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    settings.reload()
    from src.ingestion.rate_limiter import set_governor
    set_governor(None)
    settings.router_model = "gemini-3.5-flash-lite"
    settings.generation_model = "gemini-3.5-flash-lite"
    settings.fallback_model_1 = "gemini-3.5-flash-lite"
    settings.fallback_model_2 = ""
    settings.fallback_model_3 = ""
    parser = argparse.ArgumentParser(description="Run live 4-way modern RAG comparison on 35-paper corpus.")
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--systems", nargs="*", help="Subset of system keys to run (e.g. S1_HYBRID S4_ARCHGRAPH)")
    args = parser.parse_args(argv)

    eval_data = json.loads(args.eval.read_text(encoding="utf-8"))
    questions: List[Dict[str, Any]] = eval_data["questions"]

    if args.out.exists() and not args.no_resume:
        payload = json.loads(args.out.read_text(encoding="utf-8"))
    else:
        payload = {
            "benchmark": eval_data.get("name", "live_35p_eval_24"),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_config": {
                "router_model": settings.router_model,
                "generation_model": settings.generation_model,
                "embedding_model": settings.embedding_model,
            },
            "systems": {},
        }

    svc = RagService.live()
    try:
        if args.summarize_only:
            qmap = {q["id"]: q for q in questions}
            for sblock in payload.get("systems", {}).values():
                for rec in sblock.get("per_question", []):
                    q = qmap.get(rec["qid"])
                    if q:
                        answer_text = clean_for_grading(rec["answer"])
                        if not q["answerable"]:
                            declined = bool(rec["refused"] or rec["abstained"])
                            rec["strict"] = float(declined)
                            rec["concept_recall"] = float(declined)
                        else:
                            declined = bool(rec["refused"] or rec["abstained"])
                            hits = [False] * len(q["concept_groups"]) if declined else groups_satisfied(answer_text, q["concept_groups"])
                            rec["groups_hit"] = hits
                            rec["missing_group_indices"] = [i for i, h in enumerate(hits) if not h]
                            rec["concept_recall"] = round(sum(hits) / len(hits), 4) if hits else 1.0
                            rec["strict"] = float((not declined) and rec["gate_valid"] and all(hits))
                sblock["summary"] = summarize_system(sblock["per_question"])
            save_checkpoint(args.out, payload)
            _print_report(payload)
            return

        shared_client = make_timeout_client(timeout_s=35.0, max_retries=2)
        if getattr(svc.engine.router.llm, "_client", None) is None or True:
            try:
                svc.engine.router.llm._client = shared_client
            except Exception:
                pass
        for rr in (getattr(svc.engine, "reranker", None), getattr(svc.corpus.vectors, "default_reranker", None)):
            if rr is not None and hasattr(rr, "_client"):
                rr._client = shared_client
        if hasattr(svc.synthesizer.generator, "_client"):
            svc.synthesizer.generator._client = shared_client
        if hasattr(svc.corpus.vectors.embedder, "_client"):
            svc.corpus.vectors.embedder._client = shared_client

        reranker = GeminiApiReranker(client=shared_client)
        adapters = [
            LiveHybridVectorBaseline(svc.corpus.vectors, svc.synthesizer.generator, reranker=reranker, top_k=6, candidate_k=15),
            HippoRAG2Baseline(svc.corpus.graph, svc.corpus.vectors, svc.synthesizer.generator, top_k=6, client=shared_client),
            ReActAgenticGraphRAG(svc.corpus.resolver, svc.corpus.graph, svc.corpus.vectors, svc.synthesizer.generator, reranker=reranker, max_steps=5, max_passages=6, client=shared_client),
            ArchGraphLiveAdapter(svc, graph_top_k=3, vector_top_k=3),
        ]
        if args.systems:
            wanted = set(args.systems)
            adapters = [a for a in adapters if a.key in wanted]

        for adapter in adapters:
            sblock = payload["systems"].setdefault(
                adapter.key,
                {"label": adapter.label, "summary": {}, "per_question": []},
            )
            sblock["label"] = adapter.label
            done_ids = {r["qid"]: r for r in sblock.get("per_question", [])}
            ordered_records: List[Dict[str, Any]] = []

            print(f"\n>>> Running {adapter.key} ({adapter.label}) over {len(questions)} questions...", flush=True)
            if isinstance(adapter, HippoRAG2Baseline):
                t_idx0 = time.perf_counter()
                adapter._ensure_index()
                idx_s = round(time.perf_counter() - t_idx0, 2)
                sblock["index_build_s"] = idx_s
                sblock["indexed_triples"] = len(adapter._triples)
                sblock["dual_graph_nodes"] = adapter._digraph.number_of_nodes() if adapter._digraph else 0
                print(f"    HippoRAG2 dual-node index ready in {idx_s}s ({len(adapter._triples)} triples, {sblock['dual_graph_nodes']} nodes)", flush=True)

            for q in questions:
                if q["id"] in done_ids:
                    ordered_records.append(done_ids[q["id"]])
                    print(f"  [skip cached] {adapter.key} {q['id']} ({q['source_qbank_id']})", flush=True)
                    continue

                gov = get_governor()
                gov_wait0 = gov.total_wait_s
                with usage_scope() as meter:
                    t0 = time.perf_counter()
                    try:
                        res, ans = adapter.run(q["question"])
                    except AllModelsExhaustedError:
                        raise
                    except Exception as exc:
                        print(f"  [ERROR] {adapter.key} {q['id']} ({q['source_qbank_id']}): {exc}", flush=True)
                        raise
                    wall_s = time.perf_counter() - t0
                gov_wait_s = max(0.0, gov.total_wait_s - gov_wait0)
                usage_obj = summarize_usage(
                    meter,
                    router_name=getattr(res.decision, "router_model", "none"),
                    generator_name=svc.synthesizer.generator.name,
                    embedding_name=getattr(svc.corpus.vectors.embedder, "name", "gemini-embedding-001"),
                )
                usage_dict = usage_obj.model_dump()
                usage_dict["rate_limit_wait_s"] = round(max(float(usage_dict.get("rate_limit_wait_s", 0.0) or 0.0), gov_wait_s), 3)
                rec = evaluate_one(q, res, ans, usage_dict, wall_s, svc.corpus.vectors)
                ordered_records.append(rec)
                done_ids[q["id"]] = rec
                sblock["per_question"] = list(ordered_records)
                sblock["summary"] = summarize_system(ordered_records)
                payload["updated_at"] = datetime.now(timezone.utc).isoformat()
                save_checkpoint(args.out, payload)

                print(
                    f"  {adapter.key:12s} | {q['id']} ({q['source_qbank_id']}) | "
                    f"strict={int(rec['strict'])} crecall={rec['concept_recall']:.2f} prec={rec['paper_recall_at_6']} "
                    f"active={rec['active_latency_s']:.2f}s calls={rec['llm_calls']} tok={rec['total_tokens']}",
                    flush=True,
                )

            sblock["per_question"] = ordered_records
            sblock["summary"] = summarize_system(ordered_records)
            save_checkpoint(args.out, payload)

        _print_report(payload)
    finally:
        close_service(svc)


if __name__ == "__main__":
    main()

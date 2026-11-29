"""Live 4-Way Modern RAG Benchmark Runner (35-Paper Neo4j + pgvector + Gemini).

Compares four systems under identical corpus, embedder, generator, `max_passages=6` budget,
and 4-rung Citation Gate:
  S1_HYBRID    - Dense HNSW + PostgreSQL BM25 RRF + GeminiApiReranker (`top_k=6`)
  S2_HIPPORAG2 - Dual-Node Entity+Passage PPR (`alpha=0.5`, `passage_weight=0.05`) + Recognition Memory
  S3_REACT     - ReAct Iterative Tool-Calling Graph-RAG (`max_steps=5`)
  S4_ARCHGRAPH - ArchGraph-RAG (Agent Router + Cypher T1-T6 + Endpoint Bridging + PPR + 2-Turn Gap Loop)

Results checkpoint after every `(system, qid)` to `data/benchmark/live_35p_results.json` so
runs are safely resumable under free-tier Gemini pacing.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.main import RagService  # noqa: E402
from src.config import settings  # noqa: E402
from src.evaluation.benchmark_runner import groups_satisfied, strip_citations  # noqa: E402
from src.evaluation.competitor_baselines import (  # noqa: E402
    ArchGraphLiveAdapter,
    HippoRAG2Baseline,
    LiveHybridVectorBaseline,
    ReActAgenticGraphRAG,
)
from src.evaluation.faithfulness import evaluate_faithfulness  # noqa: E402
from src.generation.citation_validator import CITATION_RE, normalize_citation_brackets  # noqa: E402
from src.ingestion.rate_limiter import AllModelsExhaustedError, classify_quota_error, get_governor  # noqa: E402
from src.stores.reranker import GeminiApiReranker  # noqa: E402
from src.usage import summarize_usage, usage_scope  # noqa: E402

DEFAULT_EVAL_PATH = ROOT / "data" / "benchmark" / "live_35p_eval_24.json"
DEFAULT_OUT_PATH = ROOT / "data" / "benchmark" / "live_35p_results.json"
STRATA_ORDER = (
    "single_hop",
    "two_hop_frontier",
    "three_hop_cross_pillar",
    "implicit_bridge",
    "aggregation_caveat",
    "out_of_scope",
)


def _clean_for_grading(answer: str) -> str:
    """Strip citations and LaTeX percent escapes/delimiters so `$93.3\\%$` matches `93.3%`."""
    txt = strip_citations(answer)
    txt = txt.replace(r"\%", "%").replace("$", "")
    return txt


def _make_timeout_client(timeout_s: float = 45.0, max_retries: int = 2) -> Any:
    """Create a `google.genai.Client` with real `httpx2` timeouts, no stale keep-alive, and transient retries."""
    import httpx2
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            timeout=int(timeout_s * 1000),
            client_args={
                "timeout": httpx2.Timeout(timeout_s, connect=15.0),
                "limits": httpx2.Limits(max_keepalive_connections=0),
            },
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    if getattr(client.interactions, "sdk_configuration", None) and client.interactions.sdk_configuration.retry_config:
        client.interactions.sdk_configuration.retry_config.max_retries = 0
    orig_create = client.interactions.create
    orig_embed = client.models.embed_content

    def _with_retry(label: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        last_exc: Optional[BaseException] = None
        for attempt in range(max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if classify_quota_error(exc) is not None:
                    raise
                last_exc = exc
                if attempt < max_retries:
                    print(f"    [retry {attempt + 1}/{max_retries}] transient {label} error: {exc}", flush=True)
                    time.sleep(3.0 * (attempt + 1))
                    if label == "interactions" and kwargs.get("model"):
                        get_governor().acquire(str(kwargs["model"]), 500)
        assert last_exc is not None
        raise last_exc

    def safe_create(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("timeout", timeout_s)
        return _with_retry("interactions", orig_create, *args, **kwargs)

    def safe_embed(*args: Any, **kwargs: Any) -> Any:
        return _with_retry("embed", orig_embed, *args, **kwargs)

    client.interactions.create = safe_create  # type: ignore[method-assign]
    client.models.embed_content = safe_embed  # type: ignore[method-assign]
    return client


def _close_service(svc: Any) -> None:
    corpus = getattr(svc, "corpus", None)
    if corpus is None:
        return
    for attr in ("graph", "vectors"):
        store = getattr(corpus, attr, None)
        if store is not None and hasattr(store, "close"):
            try:
                store.close()
            except Exception:
                pass


def _pct(vals: Sequence[float]) -> float:
    return round(100.0 * sum(vals) / len(vals), 1) if vals else 0.0


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return float(s[idx])


def _projected_cost_usd(usage_dict: Dict[str, Any]) -> float:
    r_in = int(usage_dict.get("router_input_tokens", 0) or 0) + int(usage_dict.get("reranker_input_tokens", 0) or 0)
    r_out = int(usage_dict.get("router_output_tokens", 0) or 0) + int(usage_dict.get("reranker_output_tokens", 0) or 0)
    g_in = int(usage_dict.get("generator_input_tokens", 0) or 0)
    g_out = int(usage_dict.get("generator_output_tokens", 0) or 0)
    e_tok = int(usage_dict.get("embedding_tokens_est", 0) or 0)
    return (
        r_in * settings.router_input_usd_per_1m
        + r_out * settings.router_output_usd_per_1m
        + g_in * settings.generation_input_usd_per_1m
        + g_out * settings.generation_output_usd_per_1m
        + e_tok * settings.embedding_usd_per_1m
    ) / 1_000_000.0


def _paper_of_chunk(chunk_id: str) -> str:
    return chunk_id.split("::", 1)[0] if "::" in chunk_id else chunk_id


def _evaluate_one(
    q: Dict[str, Any],
    res: Any,
    ans: Any,
    usage_dict: Dict[str, Any],
    wall_s: float,
    vectors: Any,
) -> Dict[str, Any]:
    declined = bool(ans.refused or ans.abstained)
    answer_text = _clean_for_grading(ans.answer)

    passages = list(ans.context.passages) if ans.context else []
    ctx_chunk_ids = [p.chunk.chunk_id for p in passages]
    if ans.context:
        for f in ans.context.facts:
            for cid in f.chunk_ids:
                if cid not in ctx_chunk_ids:
                    ctx_chunk_ids.append(cid)

    req_papers = set(q.get("required_papers") or ())
    passage_papers = [_paper_of_chunk(p.chunk.chunk_id) for p in passages]
    all_ctx_papers = {_paper_of_chunk(cid) for cid in ctx_chunk_ids}

    paper_recall = None
    context_precision = None
    if q["answerable"] and req_papers:
        paper_recall = round(len(req_papers & all_ctx_papers) / len(req_papers), 4)
        context_precision = (
            round(sum(1 for p in passage_papers if p in req_papers) / len(passage_papers), 4)
            if passage_papers
            else 0.0
        )

    cited_ids = [c.chunk_id for c in (ans.citations or ())]
    all_needed_cids = list(
        dict.fromkeys(
            cited_ids
            + ctx_chunk_ids
            + CITATION_RE.findall(normalize_citation_brackets(ans.answer))
        )
    )
    chunks_by_id: Dict[str, Any] = {}
    if all_needed_cids:
        for ch in vectors.fetch_chunks_by_ids(all_needed_cids):
            chunks_by_id[ch.chunk_id] = ch

    faithfulness = evaluate_faithfulness(
        ans.answer,
        chunks_by_id,
        refused=ans.refused,
        abstained=ans.abstained,
    ).faithfulness_score

    gate_valid = bool(ans.final_validation and ans.final_validation.valid)

    if not q["answerable"]:
        strict_ok = declined
        concept_recall = float(declined)
        hits: List[bool] = []
        missing_idx: List[int] = []
    else:
        groups = q.get("concept_groups") or []
        hits = [False] * len(groups) if declined else groups_satisfied(answer_text, groups)
        concept_recall = round(sum(hits) / len(hits), 4) if hits else 1.0
        strict_ok = (not declined) and gate_valid and all(hits)
        missing_idx = [i for i, h in enumerate(hits) if not h]

    wait_s = float(usage_dict.get("rate_limit_wait_s", 0.0) or 0.0)
    active_s = round(max(0.0, wall_s - wait_s), 3)

    d = getattr(res, "decision", None)
    pt = dict(getattr(res, "pipeline_trace", None) or {})
    return {
        "qid": q["id"],
        "source_qbank_id": q.get("source_qbank_id", q["id"]),
        "stratum": q["stratum"],
        "hop_count": q.get("hop_count", 0),
        "answerable": bool(q["answerable"]),
        "strict": float(strict_ok),
        "concept_recall": float(concept_recall),
        "groups_hit": hits,
        "missing_group_indices": missing_idx,
        "paper_recall_at_6": paper_recall,
        "context_precision": context_precision,
        "gate_valid": gate_valid,
        "faithfulness_score": round(float(faithfulness), 4) if faithfulness is not None else None,
        "refused": bool(ans.refused),
        "abstained": bool(ans.abstained),
        "false_refusal": bool(q["answerable"] and declined),
        "active_latency_s": active_s,
        "wall_latency_s": round(wall_s, 3),
        "rate_limit_wait_s": round(wait_s, 3),
        "llm_calls": int(usage_dict.get("llm_requests_used", 0) or 0),
        "embedding_calls": int(usage_dict.get("embedding_requests_used", 0) or 0),
        "input_tokens": int(usage_dict.get("total_input_tokens", 0) or 0),
        "output_tokens": int(usage_dict.get("total_output_tokens", 0) or 0),
        "total_tokens": int(usage_dict.get("total_tokens", 0) or 0),
        "projected_cost_usd": round(_projected_cost_usd(usage_dict), 6),
        "route": d.route.value if d is not None else None,
        "template": d.cypher_template_id.value if (d is not None and d.cypher_template_id) else None,
        "flow_pattern": pt.get("flow_pattern"),
        "context_chunk_ids": ctx_chunk_ids,
        "passage_papers": passage_papers,
        "cited_ids": cited_ids,
        "answer": ans.answer,
        "usage": usage_dict,
        "extra_trace": {k: v for k, v in pt.items() if k in ("react", "hipporag2", "routing")},
    }


def _summarize_system(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ans_recs = [r for r in records if r["answerable"]]
    oos_recs = [r for r in records if not r["answerable"]]
    answered_recs = [r for r in ans_recs if not r["refused"] and not r["abstained"]]

    by_stratum = {
        s: _pct([r["strict"] for r in records if r["stratum"] == s])
        for s in STRATA_ORDER
    }
    recall_by_stratum = {
        s: _pct([r["concept_recall"] for r in records if r["stratum"] == s])
        for s in STRATA_ORDER
        if s != "out_of_scope"
    }
    active_lats = [r["active_latency_s"] for r in records]
    wall_lats = [r["wall_latency_s"] for r in records]
    llm_calls = [r["llm_calls"] for r in records]
    total_toks = [r["total_tokens"] for r in records]
    in_toks = [r["input_tokens"] for r in records]
    out_toks = [r["output_tokens"] for r in records]
    costs = [r["projected_cost_usd"] for r in records]

    return {
        "n_completed": len(records),
        "strict_overall": _pct([r["strict"] for r in records]),
        "strict_answerable": _pct([r["strict"] for r in ans_recs]),
        "strict_multi_hop": _pct([
            r["strict"]
            for r in records
            if r["stratum"] in ("two_hop_frontier", "three_hop_cross_pillar", "implicit_bridge")
        ]),
        "strict_by_stratum": by_stratum,
        "concept_recall_answerable": _pct([r["concept_recall"] for r in ans_recs]),
        "concept_recall_by_stratum": recall_by_stratum,
        "paper_recall_at_6": _pct([r["paper_recall_at_6"] for r in ans_recs if r["paper_recall_at_6"] is not None]),
        "context_precision": _pct([r["context_precision"] for r in ans_recs if r["context_precision"] is not None]),
        "citation_gate_valid_rate": _pct([float(r["gate_valid"]) for r in answered_recs]),
        "faithfulness_answerable": _pct([r["faithfulness_score"] for r in ans_recs if r["faithfulness_score"] is not None]),
        "oos_refusal_accuracy": _pct([r["strict"] for r in oos_recs]),
        "oos_hard_refusal_p6": _pct([float(r["refused"]) for r in oos_recs]),
        "false_refusal_rate": _pct([float(r["false_refusal"]) for r in ans_recs]),
        "active_latency_p50_s": round(_percentile(active_lats, 0.50), 3),
        "active_latency_p95_s": round(_percentile(active_lats, 0.95), 3),
        "wall_latency_p50_s": round(_percentile(wall_lats, 0.50), 3),
        "avg_llm_calls": round(statistics.mean(llm_calls), 2) if llm_calls else 0.0,
        "max_llm_calls": max(llm_calls) if llm_calls else 0,
        "avg_input_tokens": round(statistics.mean(in_toks), 1) if in_toks else 0.0,
        "avg_output_tokens": round(statistics.mean(out_toks), 1) if out_toks else 0.0,
        "avg_total_tokens": round(statistics.mean(total_toks), 1) if total_toks else 0.0,
        "projected_usd_per_1k_queries": round(statistics.mean(costs) * 1000.0, 2) if costs else 0.0,
    }


def _save_checkpoint(out_path: Path, payload: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)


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
                        answer_text = _clean_for_grading(rec["answer"])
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
                sblock["summary"] = _summarize_system(sblock["per_question"])
            _save_checkpoint(args.out, payload)
            _print_report(payload)
            return

        shared_client = _make_timeout_client(timeout_s=35.0, max_retries=2)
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
                rec = _evaluate_one(q, res, ans, usage_dict, wall_s, svc.corpus.vectors)
                ordered_records.append(rec)
                done_ids[q["id"]] = rec
                sblock["per_question"] = list(ordered_records)
                sblock["summary"] = _summarize_system(ordered_records)
                payload["updated_at"] = datetime.now(timezone.utc).isoformat()
                _save_checkpoint(args.out, payload)

                print(
                    f"  {adapter.key:12s} | {q['id']} ({q['source_qbank_id']}) | "
                    f"strict={int(rec['strict'])} crecall={rec['concept_recall']:.2f} prec={rec['paper_recall_at_6']} "
                    f"active={rec['active_latency_s']:.2f}s calls={rec['llm_calls']} tok={rec['total_tokens']}",
                    flush=True,
                )

            sblock["per_question"] = ordered_records
            sblock["summary"] = _summarize_system(ordered_records)
            _save_checkpoint(args.out, payload)

        _print_report(payload)
    finally:
        _close_service(svc)


if __name__ == "__main__":
    main()

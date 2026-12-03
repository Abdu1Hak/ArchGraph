"""Shared helpers for the live benchmark runners: per-question grading, run summaries, checkpoints, client setup.

Used by scripts/benchmark/live_4way.py and scripts/benchmark/v2/*. `evaluate_one` grades one answer against the
question's concept groups; `summarize_system` aggregates a list of those records.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.config import settings
from src.evaluation.benchmark_runner import groups_satisfied, strip_citations
from src.evaluation.faithfulness import evaluate_faithfulness
from src.generation.citation_validator import CITATION_RE, normalize_citation_brackets
from src.ingestion.rate_limiter import classify_quota_error, get_governor

STRATA_ORDER = (
    "single_hop",
    "two_hop_frontier",
    "three_hop_cross_pillar",
    "implicit_bridge",
    "aggregation_caveat",
    "out_of_scope",
)


def clean_for_grading(answer: str) -> str:
    """Strip citations and LaTeX percent escapes/delimiters so `$93.3\\%$` matches `93.3%`."""
    txt = strip_citations(answer)
    txt = txt.replace(r"\%", "%").replace("$", "")
    return txt


def make_timeout_client(timeout_s: float = 45.0, max_retries: int = 2) -> Any:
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


def close_service(svc: Any) -> None:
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


def pct(vals: Sequence[float]) -> float:
    return round(100.0 * sum(vals) / len(vals), 1) if vals else 0.0


def percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return float(s[idx])


def projected_cost_usd(usage_dict: Dict[str, Any]) -> float:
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


def paper_of_chunk(chunk_id: str) -> str:
    return chunk_id.split("::", 1)[0] if "::" in chunk_id else chunk_id


def evaluate_one(
    q: Dict[str, Any],
    res: Any,
    ans: Any,
    usage_dict: Dict[str, Any],
    wall_s: float,
    vectors: Any,
) -> Dict[str, Any]:
    declined = bool(ans.refused or ans.abstained)
    answer_text = clean_for_grading(ans.answer)

    passages = list(ans.context.passages) if ans.context else []
    ctx_chunk_ids = [p.chunk.chunk_id for p in passages]
    if ans.context:
        for f in ans.context.facts:
            for cid in f.chunk_ids:
                if cid not in ctx_chunk_ids:
                    ctx_chunk_ids.append(cid)

    req_papers = set(q.get("required_papers") or ())
    passage_papers = [paper_of_chunk(p.chunk.chunk_id) for p in passages]
    all_ctx_papers = {paper_of_chunk(cid) for cid in ctx_chunk_ids}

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
        "projected_cost_usd": round(projected_cost_usd(usage_dict), 6),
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


def summarize_system(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ans_recs = [r for r in records if r["answerable"]]
    oos_recs = [r for r in records if not r["answerable"]]
    answered_recs = [r for r in ans_recs if not r["refused"] and not r["abstained"]]

    by_stratum = {
        s: pct([r["strict"] for r in records if r["stratum"] == s])
        for s in STRATA_ORDER
    }
    recall_by_stratum = {
        s: pct([r["concept_recall"] for r in records if r["stratum"] == s])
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
        "strict_overall": pct([r["strict"] for r in records]),
        "strict_answerable": pct([r["strict"] for r in ans_recs]),
        "strict_multi_hop": pct([
            r["strict"]
            for r in records
            if r["stratum"] in ("two_hop_frontier", "three_hop_cross_pillar", "implicit_bridge")
        ]),
        "strict_by_stratum": by_stratum,
        "concept_recall_answerable": pct([r["concept_recall"] for r in ans_recs]),
        "concept_recall_by_stratum": recall_by_stratum,
        "paper_recall_at_6": pct([r["paper_recall_at_6"] for r in ans_recs if r["paper_recall_at_6"] is not None]),
        "context_precision": pct([r["context_precision"] for r in ans_recs if r["context_precision"] is not None]),
        "citation_gate_valid_rate": pct([float(r["gate_valid"]) for r in answered_recs]),
        "faithfulness_answerable": pct([r["faithfulness_score"] for r in ans_recs if r["faithfulness_score"] is not None]),
        "oos_refusal_accuracy": pct([r["strict"] for r in oos_recs]),
        "oos_hard_refusal_p6": pct([float(r["refused"]) for r in oos_recs]),
        "false_refusal_rate": pct([float(r["false_refusal"]) for r in ans_recs]),
        "active_latency_p50_s": round(percentile(active_lats, 0.50), 3),
        "active_latency_p95_s": round(percentile(active_lats, 0.95), 3),
        "wall_latency_p50_s": round(percentile(wall_lats, 0.50), 3),
        "avg_llm_calls": round(statistics.mean(llm_calls), 2) if llm_calls else 0.0,
        "max_llm_calls": max(llm_calls) if llm_calls else 0,
        "avg_input_tokens": round(statistics.mean(in_toks), 1) if in_toks else 0.0,
        "avg_output_tokens": round(statistics.mean(out_toks), 1) if out_toks else 0.0,
        "avg_total_tokens": round(statistics.mean(total_toks), 1) if total_toks else 0.0,
        "projected_usd_per_1k_queries": round(statistics.mean(costs) * 1000.0, 2) if costs else 0.0,
    }


def save_checkpoint(out_path: Path, payload: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)

"""Replay logged router decisions instead of calling the router LLM (saves one request per ArchGraph question).

The router writes every decision to data/cache/routing_decisions.jsonl. For a question that already has a decision
from the same router model, `install(router)` makes `router.route(question)` return a fresh copy of the most recent
one; other questions call the router as usual. Retrieval after routing is unchanged.
Note: replayed questions record 0 router calls/tokens; add one router call when comparing cost.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from src.config import settings
from src.retrieval.routing_models import RoutingDecision


def load(path: Path, model: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("router_model") == model and d.get("question"):
            out[d["question"]] = d          # later lines win
    return out


def install(router: Any, path: Path | None = None) -> Dict[str, int]:
    path = path or settings.cache_dir / "routing_decisions.jsonl"
    logged = load(path, settings.router_model)
    original = router.route
    stats = {"replayed": 0, "live": 0, "available": len(logged)}

    def route(question: str) -> RoutingDecision:
        d = logged.get(question)
        if d is None:
            stats["live"] += 1
            return original(question)
        stats["replayed"] += 1
        return RoutingDecision(**{**d, "cascade_template_ids": [], "latency_ms": 0.0})

    router.route = route
    return stats

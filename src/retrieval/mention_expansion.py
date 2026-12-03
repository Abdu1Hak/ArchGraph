"""Mention-link expansion: follow rare entities shared between chunks to reach a hidden hop.

The semantic relation graph is sparse (about 560 edges) and connects P1 -> bridge -> P2 for only about a quarter of
the chain questions. The chunk-to-entity MENTIONED_IN links are dense (about 6,000) and connect P1 -> bridge -> P2
for about 85% (scripts/benchmark/v2/graph_reachability.py). Semantic traversal and PPR ignore those links.

`MentionExpander.expand(seed_chunk_ids, question)` scores every chunk that shares an entity with a seed chunk:

    score(c) = sum over seeds s, shared entities e:  w(rank of s) * idf(e) * cross_paper(s, c)

  * only entities mentioned in 2..`max_fanout` chunks count (a common entity such as "Transformer" links
    everything and carries no signal);
  * entities already named in the question are skipped by default: the vector search already finds their
    chunks, and the hidden bridge of a chain question is, by definition, not named in it;
  * a candidate from a different paper than the seed gets `cross_paper_weight` (the next hop of a multi-paper
    question is usually in another paper).

No LLM calls; the maps are built once from the graph store and cached.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _paper(chunk_id: str) -> str:
    return chunk_id.split("::", 1)[0]


@dataclass
class ExpansionCandidate:
    chunk_id: str
    score: float
    via: List[str] = field(default_factory=list)   # canonical names of the linking entities, best first
    seed: str = ""                                 # seed chunk that contributed most


class MentionExpander:
    def __init__(self, graph: Any, max_fanout: int = 15, cross_paper_weight: float = 1.5,
                 skip_question_entities: bool = True) -> None:
        self.graph = graph
        self.max_fanout = max_fanout
        self.cross_paper_weight = cross_paper_weight
        self.skip_question_entities = skip_question_entities
        self._loaded = False
        self.ent_chunks: Dict[str, Set[str]] = defaultdict(set)
        self.chunk_ents: Dict[str, Set[str]] = defaultdict(set)
        self.names: Dict[str, List[str]] = {}
        self.n_chunks = 1

    def _load(self) -> None:
        if self._loaded:
            return
        g = self.graph.export_graph(include_chunks=True)
        chunks: Set[str] = set()
        for e in g["edges"]:
            if e["relation_type"] == "MENTIONED_IN":
                self.ent_chunks[e["source"]].add(e["target"])
                self.chunk_ents[e["target"]].add(e["source"])
                chunks.add(e["target"])
        for n in g["nodes"]:
            if n.get("entity_type") == "Chunk":
                chunks.add(n["entity_id"])
            else:
                self.names[n["entity_id"]] = [n.get("canonical_name") or n["entity_id"], *(n.get("aliases") or [])]
        self.n_chunks = max(len(chunks), 1)
        self._loaded = True

    def _named_in(self, question: str) -> Set[str]:
        q = f" {_norm(question)} "
        out = set()
        for eid, names in self.names.items():
            for name in names:
                n = _norm(name)
                if len(n) >= 3 and f" {n} " in q:
                    out.add(eid)
                    break
        return out

    def eligible(self, eid: str) -> bool:
        df = len(self.ent_chunks.get(eid, ()))
        return not eid.startswith("paper::") and 2 <= df <= self.max_fanout

    def idf(self, eid: str) -> float:
        return math.log(self.n_chunks / max(len(self.ent_chunks.get(eid, ())), 1))

    def expand(self, seed_chunk_ids: Sequence[str], question: str = "", exclude: Iterable[str] = (),
               limit: int = 10) -> List[ExpansionCandidate]:
        """Chunks linked to the seeds through rare shared entities, best first (seeds and `exclude` removed)."""
        self._load()
        skip = self._named_in(question) if (self.skip_question_entities and question) else set()
        banned = set(seed_chunk_ids) | set(exclude)
        scores: Dict[str, float] = defaultdict(float)
        via: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        by_seed: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for rank, s in enumerate(seed_chunk_ids):
            w = 1.0 / (1.0 + rank)
            for e in self.chunk_ents.get(s, ()):
                if e in skip or not self.eligible(e):
                    continue
                idf = self.idf(e)
                for c in self.ent_chunks[e]:
                    if c in banned:
                        continue
                    contrib = w * idf * (self.cross_paper_weight if _paper(c) != _paper(s) else 1.0)
                    scores[c] += contrib
                    via[c][e] += contrib
                    by_seed[c][s] += contrib
        order = sorted(scores, key=lambda c: (-scores[c], c))[:limit]
        return [ExpansionCandidate(c, round(scores[c], 4),
                                   [self.names.get(e, [e])[0] for e, _ in sorted(via[c].items(), key=lambda t: -t[1])][:3],
                                   max(by_seed[c], key=by_seed[c].get))
                for c in order]

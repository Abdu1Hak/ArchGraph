"""Mechanical checks for genuine chain questions (shape `strong_chain`), no API calls.

Runs the standard draft validator, then:
  * `bridge` is set, absent from the question, and present (name or alias) in gold chunks of 2+ different papers
  * lexical hardness: a BM25 search of the question over all indexed chunks ranks at least one gold chunk in the
    top 15 (findable anchor) and at least one gold chunk below rank 25 (the hidden hop)
    python scripts/bench_v2_chain_check.py data/benchmark/v2/drafts/chain_a.jsonl [more.jsonl ...]
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import bench_v2_validate_drafts as v  # noqa: E402

CHUNK_DIR = v.CHUNK_DIR
STOP = set("the a an of and or to in on for with by from is are was were be as at that this it its which what how why does do did "
           "their they them than then also into over under about between across both each can could would should has have had not".split())
v.SHAPES["A"].add("strong_chain")


def load_chunks() -> dict[str, str]:
    out = {}
    for f in CHUNK_DIR.glob("*.md"):
        t = f.read_text(encoding="utf-8")
        for m in re.finditer(r"^## \[([^\]]+)\]\n(.*?)(?=^## \[|\Z)", t, flags=re.M | re.S):
            out[m.group(1)] = m.group(2)
    return out


def toks(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9][a-z0-9\-\.]*[a-z0-9]|[a-z0-9]", v.norm(s)) if w not in STOP]


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.ids = list(docs)
        self.tf = [Counter(toks(docs[i])) for i in self.ids]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(self.ids)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.k1, self.b = k1, b

    def rank(self, query: str) -> dict[str, int]:
        q = [w for w in toks(query) if w in self.idf]
        scores = []
        for c, L in zip(self.tf, self.len):
            s = 0.0
            for w in q:
                f = c.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            scores.append(s)
        order = sorted(range(len(self.ids)), key=lambda i: -scores[i])
        return {self.ids[i]: r for r, i in enumerate(order, 1)}


def check_chain(rec: dict, text: dict[str, str], bm: BM25) -> list[str]:
    errs: list[str] = []
    bridge = (rec.get("bridge") or "").strip()
    if not bridge:
        return ["missing bridge"]
    names = [bridge] + [a for a in (rec.get("bridge_aliases") or []) if a]
    q = rec["question"]
    for nme in names:
        if v.present(q, nme):
            errs.append(f"bridge/alias appears in the question: {nme!r}")
    papers = {c.split("::")[0] for c in rec["gold_chunk_ids"] if c in text and any(v.present(text[c], n) for n in names)}
    if len(papers) < 2:
        errs.append(f"bridge found in gold chunks of {len(papers)} paper(s), need 2+")
    ranks = bm.rank(q)
    gr = sorted(ranks.get(c, 9999) for c in rec["gold_chunk_ids"])
    if gr and gr[0] > 15:
        errs.append(f"no anchor: best gold chunk ranks {gr[0]} for the question (need <= 15)")
    if gr and gr[-1] <= 25:
        errs.append(f"too easy: every gold chunk is in the top 25 (ranks {gr}); the hidden hop must rank below 25")
    rec["_bm25_ranks"] = gr
    return errs


def main(paths: list[str]) -> int:
    text = load_chunks()
    bm = BM25(text)
    chunks = set(text)
    bad = total = 0
    for path in paths:
        for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            total += 1
            rec = json.loads(line)
            errs = v.check(rec, chunks)
            if rec.get("shape") == "strong_chain" and not errs:
                errs += check_chain(rec, text, bm)
            elif rec.get("shape") != "strong_chain":
                errs.append("shape must be strong_chain")
            if errs:
                bad += 1
                print(f"{path}:{n} [{rec.get('id')}]: " + "; ".join(errs))
    print(f"{total} records, {bad} with errors")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

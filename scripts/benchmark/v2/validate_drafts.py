"""Mechanical checks for benchmark v2 draft questions (no API calls).

Checks every JSONL line against the rules in data/benchmark/v2/GUIDELINES.md that can be verified
without reading comprehension: schema, chunk IDs exist, bucket A spans 2+ papers, accepted phrases
do not appear in the question, phrase lengths, generic phrases.

Usage:
    python -m scripts.benchmark.v2.validate_drafts data/benchmark/v2/drafts/a1.jsonl [more.jsonl ...]
Exit code 1 if any line has an error.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHUNK_DIR = ROOT / "data" / "benchmark" / "v2" / "chunks"
SHAPES = {"A": {"named_chain", "hidden_target", "distant_connection"}, "B": {"single_fact"},
          "C": {"out_of_corpus", "false_premise", "missing_fact"}}
GENERIC = {"model", "models", "attention", "training", "performance", "method", "layer", "paper", "llm", "data"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^a-z0-9%.+\-]+", " ", s)
    return " ".join(s.split())


def present(text: str, phrase: str) -> bool:
    p = norm(phrase)
    return bool(p) and re.search(r"(?<![a-z0-9])" + re.escape(p) + r"(?![a-z0-9])", norm(text)) is not None


def known_chunk_ids() -> set[str]:
    ids: set[str] = set()
    for f in CHUNK_DIR.glob("*.md"):
        ids.update(re.findall(r"^## \[([^\]]+)\]", f.read_text(encoding="utf-8"), flags=re.M))
    return ids


def check(rec: dict, chunks: set[str]) -> list[str]:
    errs: list[str] = []
    for k in ("id", "bucket", "shape", "question", "reference_answer", "required_facts", "gold_chunk_ids", "answerable"):
        if k not in rec:
            errs.append(f"missing field {k}")
    if errs:
        return errs
    b, shape = rec["bucket"], rec["shape"]
    if b not in SHAPES or shape not in SHAPES[b]:
        return [f"bad bucket/shape {b}/{shape}"]
    q = rec["question"]
    unanswerable = shape in {"out_of_corpus", "missing_fact"}
    if rec["answerable"] == unanswerable:
        errs.append("answerable flag does not match shape")
    for cid in rec["gold_chunk_ids"]:
        if cid not in chunks:
            errs.append(f"unknown gold chunk {cid}")
    facts = rec["required_facts"]
    if unanswerable:
        if facts:
            errs.append("unanswerable question must have no required facts")
        return errs
    lo, hi = {"A": (2, 4), "B": (1, 2), "C": (1, 2)}[b]
    if not lo <= len(facts) <= hi:
        errs.append(f"{len(facts)} required facts, expected {lo}-{hi}")
    if b == "A":
        papers = {c.split("::")[0] for c in rec["gold_chunk_ids"]}
        if len(papers) < 2:
            errs.append("bucket A needs gold chunks from 2+ papers")
    for i, f in enumerate(facts):
        acc = f.get("accept") or []
        if not 2 <= len(acc) <= 6:
            errs.append(f"fact {i}: {len(acc)} accepted phrases, expected 2-6")
        for p in acc:
            if len(norm(p).split()) > 4:
                errs.append(f"fact {i}: phrase too long: {p!r}")
            if norm(p) in GENERIC:
                errs.append(f"fact {i}: generic phrase {p!r}")
            if present(q, p):
                errs.append(f"fact {i}: phrase appears in question: {p!r}")
        for cid in f.get("chunk_ids") or []:
            if cid not in rec["gold_chunk_ids"]:
                errs.append(f"fact {i}: chunk {cid} not in gold_chunk_ids")
        if not f.get("chunk_ids"):
            errs.append(f"fact {i}: no supporting chunk_ids")
    return errs


def main(paths: list[str]) -> int:
    chunks = known_chunk_ids()
    bad = total = 0
    seen: set[str] = set()
    for path in paths:
        for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            total += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"{path}:{n}: invalid JSON: {e}")
                bad += 1
                continue
            errs = check(rec, chunks)
            if rec.get("id") in seen:
                errs.append("duplicate id")
            seen.add(rec.get("id"))
            if errs:
                bad += 1
                print(f"{path}:{n} [{rec.get('id')}]: " + "; ".join(errs))
    print(f"{total} records, {bad} with errors")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

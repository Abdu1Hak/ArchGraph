"""Aggregate repeated benchmark v2 runs (tags ct_r1, ct_r2, ...) into mean pass rates with paired bootstrap intervals.

    python -m scripts.benchmark.v2.report_repeats --tags ct_r1 ct_r2 ct_r3 --set chain_test.json
Per question the pass rate is the fraction of repeats it passed; system means average those, and the paired
bootstrap resamples QUESTIONS (not runs), so the interval reflects question sampling as well as run noise.
Readable gold = chunks whose text is in the answer prompt (`passage_chunk_ids`; recovered for older records).

Two pass metrics:
  lexical  `strict` from the run: every accepted-phrase group present, not declined, citations valid.
  judged   blind LLM judge (scripts/benchmark/v2/judge.py) says every required fact is asserted without
           contradiction, and citations are valid. Printed only when every record has a verdict.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

from src.evaluation.stats import paired_bootstrap

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "data" / "benchmark" / "v2"
NAMES = {"S0_ORACLE": "Oracle (gold)", "S1_HYBRID": "Hybrid RAG", "S1B_HYBRID2P": "Hybrid 2-pass",
         "S2_HIPPORAG2": "HippoRAG 2", "S4_ARCHGRAPH": "ArchGraph-RAG"}


def load(tag: str) -> dict[str, dict[str, dict]]:
    d: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in glob.glob(str(V2 / "results" / f"{tag}_k*.json")):
        for sid, blk in json.loads(Path(f).read_text(encoding="utf-8"))["systems"].items():
            for r in blk["per_question"]:
                d[sid][r["qid"]] = r
    verdicts: dict[str, dict] = {}
    for f in glob.glob(str(V2 / "judged" / f"{tag}_k*.json")):
        verdicts.update(json.loads(Path(f).read_text(encoding="utf-8")))
    for sid, recs in d.items():
        for qid, r in recs.items():
            v = verdicts.get(f"{sid}|{qid}")
            r["judged"] = None if v is None else float(bool(v.get("correct")) and bool(r.get("gate_valid", True)))
    return d


def readable(r: dict) -> list[str]:
    return r["passage_chunk_ids"] if "passage_chunk_ids" in r else r["context_chunk_ids"][: len(r["passage_papers"])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--set", default="chain_test.json")
    ap.add_argument("--borrow", action="append", default=[],
                    help="SYSTEM=tagA,tagB,...: take SYSTEM for repeat i from tag i (a system not rerun, e.g. HippoRAG 2)")
    args = ap.parse_args()
    runs = [load(t) for t in args.tags]
    for spec in args.borrow:
        sid, tags = spec.split("=", 1)
        for run, tag in zip(runs, tags.split(",")):
            run[sid] = load(tag)[sid]
        print(f"{NAMES.get(sid, sid)} taken from {tags} (not rerun)")
    systems = [s for s in NAMES if all(s in r for r in runs)]
    qs = sorted(set.intersection(*[set(r[s]) for r in runs for s in systems]))
    print(f"{args.set}: {len(qs)} questions x {len(runs)} repeats ({', '.join(args.tags)})\n")
    has_judged = all(r[s][q]["judged"] is not None for r in runs for s in systems for q in qs)
    metrics = ["strict"] + (["judged"] if has_judged else [])
    per_q = {(m, s): [statistics.mean(float(r[s][q][m] >= 1) for r in runs) for q in qs] for m in metrics for s in systems}
    head = f"{'':15s}{'lexical pass':>13s}{'per-repeat':>16s}"
    head += f"{'judged pass':>13s}{'per-repeat':>16s}" if has_judged else ""
    print(head + f"{'readable gold':>15s}{'all-gold Qs':>13s}{'declined':>10s}{'calls':>7s}{'$/1K':>7s}{'p50 s':>7s}")
    for s in systems:
        recs = [r[s][q] for r in runs for q in qs]
        line = f"{NAMES[s]:15s}"
        for m in metrics:
            reps = [100 * statistics.mean(float(r[s][q][m] >= 1) for q in qs) for r in runs]
            line += f"{statistics.mean(reps):>12.1f}%{' / '.join(f'{x:.0f}' for x in reps):>16s}"
        gr = 100 * statistics.mean(len(set(x["gold_chunk_ids"]) & set(readable(x))) / len(x["gold_chunk_ids"]) for x in recs)
        allg = statistics.mean(float(set(x["gold_chunk_ids"]) <= set(readable(x))) for x in recs) * len(qs)
        line += (f"{gr:>14.0f}%{allg:>9.1f}/{len(qs)}"
                 f"{statistics.mean(float(x['refused'] or x['abstained']) for x in recs) * len(qs):>10.1f}"
                 f"{statistics.mean(x['llm_calls'] for x in recs):>7.1f}"
                 f"{1000 * statistics.mean(x['projected_cost_usd'] for x in recs):>7.2f}"
                 f"{statistics.median(x['active_latency_s'] for x in recs):>7.1f}")
        print(line)
    if "S4_ARCHGRAPH" in systems:
        for m in metrics:
            print(f"\npaired bootstrap over questions, {m} pass (mean difference, 95% interval):")
            for s in systems:
                if s in ("S4_ARCHGRAPH", "S0_ORACLE"):
                    continue
                d, lo, hi = paired_bootstrap(per_q[(m, "S4_ARCHGRAPH")], per_q[(m, s)])
                print(f"  ArchGraph-RAG minus {NAMES[s]:14s} {100 * d:+5.1f} points  [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    if has_judged:
        agree = [float((x["strict"] >= 1) == (x["judged"] >= 1)) for r in runs for s in systems for x in (r[s][q] for q in qs)]
        lex_only = sum(1 for r in runs for s in systems for q in qs if r[s][q]["strict"] >= 1 and r[s][q]["judged"] < 1)
        jud_only = sum(1 for r in runs for s in systems for q in qs if r[s][q]["strict"] < 1 and r[s][q]["judged"] >= 1)
        print(f"\nlexical vs judged agreement {100 * statistics.mean(agree):.0f}%; lexical-only passes {lex_only}, "
              f"judged-only passes {jud_only}")
    stab = {s: statistics.mean(float(0 < p < 1) for p in per_q[(metrics[-1], s)]) for s in systems}
    print(f"\nshare of questions whose {metrics[-1]} outcome changed between repeats: "
          + ", ".join(f"{NAMES[s]} {100 * v:.0f}%" for s, v in stab.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

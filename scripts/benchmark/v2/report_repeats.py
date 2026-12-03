"""Aggregate repeated benchmark v2 runs (tags ct_r1, ct_r2, ...) into mean pass rates with paired bootstrap intervals.

    python -m scripts.benchmark.v2.report_repeats --tags ct_r1 ct_r2 ct_r3 --set chain_test.json
Per question the pass rate is the fraction of repeats it passed; system means average those, and the paired
bootstrap resamples QUESTIONS (not runs), so the interval reflects question sampling as well as run noise.
Readable gold = chunks whose text is in the answer prompt (`passage_chunk_ids`; recovered for older records).
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from src.evaluation.stats import paired_bootstrap

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "data" / "benchmark" / "v2"
NAMES = {"S1_HYBRID": "Hybrid RAG", "S2_HIPPORAG2": "HippoRAG 2", "S4_ARCHGRAPH": "ArchGraph-RAG"}


def load(tag: str) -> dict[str, dict[str, dict]]:
    d: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in glob.glob(str(V2 / "results" / f"{tag}_k*.json")):
        for sid, blk in json.loads(Path(f).read_text(encoding="utf-8"))["systems"].items():
            for r in blk["per_question"]:
                d[sid][r["qid"]] = r
    return d


def readable(r: dict) -> list[str]:
    return r["passage_chunk_ids"] if "passage_chunk_ids" in r else r["context_chunk_ids"][: len(r["passage_papers"])]


def boot(vals_a: list[float], vals_b: list[float], n: int = 10000, seed: int = 1) -> tuple[float, float, float]:
    rng = random.Random(seed)
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    m = statistics.mean(diffs)
    samples = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return m, samples[int(0.025 * n)], samples[int(0.975 * n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--set", default="chain_test.json")
    args = ap.parse_args()
    runs = [load(t) for t in args.tags]
    qs = sorted(set.intersection(*[set(r[s]) for r in runs for s in NAMES]))
    print(f"{args.set}: {len(qs)} questions x {len(runs)} repeats ({', '.join(args.tags)})\n")
    per_q = {s: [statistics.mean(float(r[s][q]["strict"] >= 1) for r in runs) for q in qs] for s in NAMES}
    print(f"{'':14s}{'mean strict pass':>18s}{'per-repeat':>22s}{'readable gold':>15s}{'all-gold Qs':>13s}{'declined':>10s}{'calls':>7s}{'$/1K':>7s}{'p50 s':>7s}")
    for s, n in NAMES.items():
        reps = [100 * statistics.mean(float(r[s][q]["strict"] >= 1) for q in qs) for r in runs]
        recs = [r[s][q] for r in runs for q in qs]
        gr = 100 * statistics.mean(len(set(x["gold_chunk_ids"]) & set(readable(x))) / len(x["gold_chunk_ids"]) for x in recs)
        allg = statistics.mean(float(set(x["gold_chunk_ids"]) <= set(readable(x))) for x in recs) * len(qs)
        print(f"{n:14s}{statistics.mean(reps):>17.1f}%{' / '.join(f'{x:.0f}' for x in reps):>22s}{gr:>14.0f}%{allg:>9.1f}/{len(qs)}"
              f"{statistics.mean(float(x['refused'] or x['abstained']) for x in recs) * len(qs):>10.1f}{statistics.mean(x['llm_calls'] for x in recs):>7.1f}"
              f"{1000 * statistics.mean(x['projected_cost_usd'] for x in recs):>7.2f}{statistics.median(x['active_latency_s'] for x in recs):>7.1f}")
    print("\npaired bootstrap over questions (mean pass-rate difference, 95% interval):")
    for s in ("S1_HYBRID", "S2_HIPPORAG2"):
        m, lo, hi = paired_bootstrap(per_q["S4_ARCHGRAPH"], per_q[s])
        print(f"  ArchGraph-RAG minus {NAMES[s]:12s} {100 * m:+5.1f} points  [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    stab = {s: statistics.mean(float(0 < p < 1) for p in per_q[s]) for s in NAMES}
    print("\nshare of questions whose outcome changed between repeats (run-to-run instability): " + ", ".join(f"{NAMES[s]} {100 * v:.0f}%" for s, v in stab.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

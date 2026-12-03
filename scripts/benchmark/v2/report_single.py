"""Score one benchmark v2 run (all systems) on the questions every system completed, with paired bootstrap intervals.

    python -m scripts.benchmark.v2.report_single --tag t3_r1 --set test_set.json
Questions listed in excluded.json (human spot-check) are left out. Groups: all, multi-hop (bucket A), strong-hop
multi-hop, should-decline (bucket C).
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "data" / "benchmark" / "v2"
NAMES = {"S1_HYBRID": "Hybrid RAG", "S2_HIPPORAG2": "HippoRAG 2", "S4_ARCHGRAPH": "ArchGraph-RAG"}


def boot(d: list[float], n: int = 10000) -> tuple[float, float]:
    rng = random.Random(1)
    s = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(n))
    return s[int(0.025 * n)], s[int(0.975 * n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", default="test_set.json")
    args = ap.parse_args()
    qs = {q["id"]: q for q in json.loads((V2 / args.set).read_text(encoding="utf-8"))["questions"]}
    exc = set(json.loads((V2 / "excluded.json").read_text(encoding="utf-8-sig")))
    runs: dict[str, dict] = {}
    for f in glob.glob(str(V2 / "results" / f"{args.tag}_k*.json")):
        for sid, blk in json.loads(Path(f).read_text(encoding="utf-8"))["systems"].items():
            for r in blk["per_question"]:
                runs.setdefault(sid, {})[r["qid"]] = r
    systems = [s for s in NAMES if s in runs]
    common = sorted(set.intersection(*(set(runs[s]) for s in systems)) - exc)
    print(f"{args.tag}: {len(common)} questions answered by every system ({len(exc)} spot-check exclusions)")
    groups = {
        "All": common,
        "Multi-hop": [q for q in common if qs[q]["bucket"] == "A"],
        "Multi-hop, strong hop": [q for q in common if qs[q]["bucket"] == "A" and qs[q].get("hop_quality") == "strong"],
        "Should-decline": [q for q in common if qs[q]["bucket"] == "C"],
    }
    for name, ids in groups.items():
        if not ids:
            continue
        print(f"\n{name} (n={len(ids)})")
        for s in systems:
            rs = [runs[s][q] for q in ids]
            print(f"  {NAMES[s]:14s} pass {100 * st.mean(r['strict'] for r in rs):5.1f}%   calls {st.mean(r['llm_calls'] for r in rs):.1f}"
                  f"   $/1K {1000 * st.mean(r['projected_cost_usd'] for r in rs):.2f}   p50 {st.median(r['active_latency_s'] for r in rs):.1f} s")
        for b in systems:
            if b == "S4_ARCHGRAPH":
                continue
            d = [runs["S4_ARCHGRAPH"][q]["strict"] - runs[b][q]["strict"] for q in ids]
            lo, hi = boot(d)
            print(f"  ArchGraph-RAG minus {NAMES[b]:11s} {100 * st.mean(d):+5.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                  f"   ArchGraph-only passes {sum(x > 0 for x in d)}, baseline-only {sum(x < 0 for x in d)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

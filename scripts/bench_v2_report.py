"""Aggregate benchmark v2 results (all shards of a run tag) into tables and a stats JSON.

    python scripts/bench_v2_report.py --tag r1
Excluded questions (from the human spot-check) are read from data/benchmark/v2/excluded.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
from make_report_figures import mcnemar_exact, wilson  # noqa: E402

V2 = ROOT / "data" / "benchmark" / "v2"
NAMES = {"S1_HYBRID": "Hybrid RAG (k=6)", "S2_HIPPORAG2": "HippoRAG 2", "S4_ARCHGRAPH": "ArchGraph-RAG"}


def load(tag: str, excluded: set[str], key: str = "strict") -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for f in sorted(glob.glob(str(V2 / "results" / f"{tag}_k*.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for sid, blk in d["systems"].items():
            for r in blk["per_question"]:
                if r["qid"] not in excluded:
                    out[sid][r["qid"]] = r
    return out


def pct(vals) -> float:
    vals = list(vals)
    return round(100 * sum(vals) / len(vals), 1) if vals else float("nan")


def chunk_recall(r: dict) -> float | None:
    gold = set(r.get("gold_chunk_ids") or [])
    if not gold or not r["answerable"]:
        return None
    return len(gold & set(r.get("context_chunk_ids") or [])) / len(gold)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "bench_v2_stats.json"))
    args = ap.parse_args()
    ex_path = V2 / "excluded.json"
    excluded = set(json.loads(ex_path.read_text(encoding="utf-8-sig")).keys()) if ex_path.exists() else set()
    data = load(args.tag, excluded)
    systems = [s for s in NAMES if s in data]
    qids = sorted(set.intersection(*[set(data[s]) for s in systems]))
    print(f"tag {args.tag}: {len(qids)} questions answered by all systems, {len(excluded)} excluded\n")

    def sel(pred):
        return [q for q in qids if pred(data[systems[0]][q])]

    groups = {
        "A all (multi-hop)": sel(lambda r: r["bucket"] == "A"),
        "  A strong-hop": sel(lambda r: r["bucket"] == "A" and r["hop_quality"] == "strong"),
        "  A weak-hop": sel(lambda r: r["bucket"] == "A" and r["hop_quality"] == "weak"),
        "  named_chain": sel(lambda r: r["shape"] == "named_chain"),
        "  hidden_target": sel(lambda r: r["shape"] == "hidden_target"),
        "  distant_connection": sel(lambda r: r["shape"] == "distant_connection"),
        "B single-fact": sel(lambda r: r["bucket"] == "B"),
        "C all (should decline/correct)": sel(lambda r: r["bucket"] == "C"),
        "  out_of_corpus": sel(lambda r: r["shape"] == "out_of_corpus"),
        "  missing_fact": sel(lambda r: r["shape"] == "missing_fact"),
        "  false_premise": sel(lambda r: r["shape"] == "false_premise"),
    }
    stats: dict = {"tag": args.tag, "n": len(qids), "excluded": sorted(excluded), "groups": {}, "vs_archgraph": {},
                   "systems": {}}
    w = max(len(g) for g in groups)
    print(f"{'strict pass %  (n)':{w + 8}s}" + "".join(f"{NAMES[s]:>22s}" for s in systems))
    for g, ids in groups.items():
        row, cell = f"{g:{w}s} ({len(ids):3d})", {}
        for s in systems:
            k = sum(data[s][q]["strict"] >= 1 for q in ids)
            lo, hi = wilson(k, len(ids))
            cell[s] = {"passed": k, "pct": pct(data[s][q]["strict"] >= 1 for q in ids), "ci95": [round(100 * lo, 1), round(100 * hi, 1)]}
            row += f"{cell[s]['pct']:>12.1f} [{cell[s]['ci95'][0]:.0f}-{cell[s]['ci95'][1]:.0f}]"
        stats["groups"][g.strip()] = {"n": len(ids), **cell}
        print(row)

    print("\nPaired comparison on bucket A (exact McNemar):")
    base = "S4_ARCHGRAPH"
    for s in systems:
        if s == base:
            continue
        ids = groups["A all (multi-hop)"]
        b = sum(data[base][q]["strict"] >= 1 and data[s][q]["strict"] < 1 for q in ids)
        c = sum(data[s][q]["strict"] >= 1 and data[base][q]["strict"] < 1 for q in ids)
        p = mcnemar_exact(b, c)
        stats["vs_archgraph"][s] = {"only_archgraph": b, "only_baseline": c, "p": round(p, 4)}
        print(f"  vs {NAMES[s]:18s} only ArchGraph {b:3d} | only {NAMES[s]} {c:3d} | p = {p:.4f}")

    print("\nRetrieval, safety and cost (answerable A+B unless noted):")
    hdr = ["chunk recall %", "paper recall %", "false refusal %", "decline acc % (C unans.)", "avg calls", "avg tokens", "$/1K", "p50 s"]
    print(f"{'':20s}" + "".join(f"{h:>24s}" for h in hdr))
    for s in systems:
        recs = [data[s][q] for q in qids]
        ans = [r for r in recs if r["answerable"] and r["bucket"] in ("A", "B")]
        unans = [r for r in recs if not r["answerable"]]
        cr = [x for x in (chunk_recall(r) for r in ans) if x is not None]
        pr = [r["paper_recall_at_6"] for r in ans if r["paper_recall_at_6"] is not None]
        fr = [r for r in recs if r["answerable"]]
        m = {"chunk_recall": pct(cr), "paper_recall": pct(pr),
             "false_refusal": pct(r["false_refusal"] for r in fr),
             "decline_acc": pct(r["strict"] >= 1 for r in unans),
             "avg_calls": round(statistics.mean(r["llm_calls"] for r in recs), 2),
             "avg_tokens": round(statistics.mean(r["total_tokens"] for r in recs)),
             "usd_per_1k": round(1000 * statistics.mean(r["projected_cost_usd"] for r in recs), 2),
             "p50_active_s": round(statistics.median(r["active_latency_s"] for r in recs), 2)}
        stats["systems"][s] = m
        print(f"{NAMES[s]:20s}" + "".join(f"{v:>24}" for v in m.values()))
    Path(args.out).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\nwrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

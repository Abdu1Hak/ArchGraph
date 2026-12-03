"""Score retrieval-only traces (diag/{tag}_k*.jsonl from diag_retrieval) on gold recall.

    python -m scripts.benchmark.v2.diag_score --tags cd_hyb cd_arch_pool_exp
Per tag: questions, readable gold recall, questions with all gold in the final context, and P2 recall (the last
gold chunk, the hidden hop of a chain question). Paired on the questions every listed tag completed.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DIAG = ROOT / "data" / "benchmark" / "v2" / "diag"


def load(tag: str) -> dict[str, dict]:
    out = {}
    for f in glob.glob(str(DIAG / f"{tag}_k*.jsonl")):
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["qid"]] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    args = ap.parse_args()
    runs = {t: load(t) for t in args.tags}
    common = set.intersection(*(set(r) for r in runs.values())) if runs else set()
    print(f"{len(common)} questions completed by every tag\n")
    print(f"{'tag':28s}{'gold recall':>12s}{'all-gold':>10s}{'P2 recall':>11s}{'expansion kept gold':>21s}")
    for t, r in runs.items():
        recs = [r[q] for q in sorted(common)]
        if not recs:
            continue
        g = sum(len(set(x["gold_chunk_ids"]) & set(x["final_context"])) for x in recs)
        n = sum(len(x["gold_chunk_ids"]) for x in recs)
        allg = sum(set(x["gold_chunk_ids"]) <= set(x["final_context"]) for x in recs)
        p2 = sum(x["gold_chunk_ids"][-1] in x["final_context"] for x in recs)
        exp = sum(len(set((x.get("pipeline_trace") or {}).get("unified_rerank", {}).get("expansion_kept", []))
                      & set(x["gold_chunk_ids"])) for x in recs)
        print(f"{t:28s}{100 * g / n:>11.0f}%{allg:>6d}/{len(recs)}{p2:>7d}/{len(recs)}{exp:>21d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

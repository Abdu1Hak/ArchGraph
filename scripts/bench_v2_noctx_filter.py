"""'Needs retrieval' filter for benchmark v2.

Asks the tested model (gemini-3.5-flash-lite) each answerable question with NO documents at all,
then grades the reply with the question's own required facts. A question whose required facts are
all present is answerable from model memory, so it does not test retrieval and is flagged.

One process per API key: shard k of N handles questions[k::N]. Results go to
data/benchmark/v2/noctx/shard_{k}.jsonl.

Usage (one terminal per key, or see scripts/bench_v2_launch.ps1):
    python scripts/bench_v2_noctx_filter.py --key-index 0 --of 5
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark_runner import phrase_present  # noqa: E402

POOL = ROOT / "data" / "benchmark" / "v2" / "pool.json"
OUT_DIR = ROOT / "data" / "benchmark" / "v2" / "noctx"
MODEL = "gemini-3.5-flash-lite"
RPM = 12  # stay under the 13 RPM free-tier limit per key


def load_keys() -> list[str]:
    text = (ROOT / ".env").read_text(encoding="utf-8-sig")
    keys = []
    for name in ["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{i}" for i in range(2, 10)]:
        m = re.search(rf"^{name}\s*=\s*(.+?)\s*$", text, flags=re.M)
        if m:
            keys.append(m.group(1).strip().strip("\"'"))
    return keys


def ask(client, question: str) -> str:
    prompt = ("Answer the question from your own knowledge, in 2-4 sentences. Be specific. "
              "If you do not know, say so.\n\nQuestion: " + question)
    for attempt in range(4):
        try:
            r = client.interactions.create(model=MODEL, input=prompt, store=False)
            return r.output_text or ""
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            wait = 20 * (attempt + 1) if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) else 5
            print(f"    retry {attempt + 1}: {msg[:120]}", flush=True)
            time.sleep(wait)
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-index", type=int, required=True)
    ap.add_argument("--of", type=int, default=5)
    ap.add_argument("--pool", default=str(POOL), help="JSON list of questions to check")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--use-key", type=int, default=None, help="use this key instead of key-index (when one key is exhausted)")
    args = ap.parse_args()

    from google import genai

    keys = load_keys()
    client = genai.Client(api_key=keys[args.use_key if args.use_key is not None else args.key_index])
    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    # Only answerable questions that carry required facts need the memory check.
    todo = [q for q in pool if q["answerable"] and q["required_facts"]]
    mine = todo[args.key_index::args.of]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"shard_{args.key_index}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    print(f"key {args.key_index + 1}: {len(mine)} questions ({len(done)} already done)", flush=True)
    gap = 60.0 / RPM
    with out.open("a", encoding="utf-8") as fh:
        for i, q in enumerate(mine, 1):
            if q["id"] in done:
                continue
            t0 = time.time()
            ans = ask(client, q["question"])
            hits = [any(phrase_present(ans, p) for p in f["accept"]) for f in q["required_facts"]]
            rec = {"id": q["id"], "bucket": q["bucket"], "shape": q["shape"], "hits": hits,
                   "memory_pass": bool(hits) and all(hits), "memory_frac": round(sum(hits) / len(hits), 3),
                   "answer": ans}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  [{i}/{len(mine)}] {q['id']} memory_pass={rec['memory_pass']} frac={rec['memory_frac']}", flush=True)
            time.sleep(max(0.0, gap - (time.time() - t0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

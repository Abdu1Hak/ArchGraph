"""Judge saved benchmark v2 answers with the blind LLM answer judge (src/evaluation/answer_judge.py).

Reads results/{tag}_k*.json, judges every answerable, non-declined record not judged yet, and writes
judged/{tag}_k{key}.json  ({"<system>|<qid>": verdict}). Declined answers are not sent (they fail either way).
Shard s of N takes records s::N (sorted), on API key s. Resumable.

    python -m scripts.benchmark.v2.judge --tags ct_r1 --set chain_test.json --key-index 0 --of 5
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from src.config import settings
from src.evaluation import live_eval as le
from src.evaluation.answer_judge import DEFAULT_JUDGE_MODEL, AnswerJudge
from src.evaluation.api_keys import load_keys
from src.ingestion.rate_limiter import set_governor

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "data" / "benchmark" / "v2"


def load_records(tag: str) -> dict[str, dict]:
    out = {}
    for f in sorted(glob.glob(str(V2 / "results" / f"{tag}_k*.json"))):
        for sid, blk in json.loads(Path(f).read_text(encoding="utf-8"))["systems"].items():
            for r in blk["per_question"]:
                out[f"{sid}|{r['qid']}"] = r
    return out


def load_verdicts(tag: str) -> dict[str, dict]:
    out = {}
    for f in glob.glob(str(V2 / "judged" / f"{tag}_k*.json")):
        out.update(json.loads(Path(f).read_text(encoding="utf-8")))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--set", default="chain_test.json")
    ap.add_argument("--key-index", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--model", default=DEFAULT_JUDGE_MODEL)
    args = ap.parse_args()
    settings.reload()
    set_governor(None)
    settings.gemini_api_key = load_keys()[args.key_index]
    judge = AnswerJudge(client=le.make_timeout_client(timeout_s=35.0, max_retries=6), model=args.model)
    qs = {q["id"]: q for q in json.loads((V2 / args.set).read_text(encoding="utf-8"))["questions"]}
    for tag in args.tags:
        recs = load_records(tag)
        done = load_verdicts(tag)
        out_path = V2 / "judged" / f"{tag}_k{args.key_index}.json"
        mine = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        todo = [k for k in sorted(recs)[args.key_index::args.of] if k not in done and k.split("|")[1] in qs]
        print(f">>> {tag}: {len(todo)} to judge on key {args.key_index + 1}", flush=True)
        for n, k in enumerate(todo, 1):
            r, q = recs[k], qs[k.split("|")[1]]
            if not q["answerable"] or r["refused"] or r["abstained"]:
                mine[k] = {"correct": False, "declined": True, "skipped": True}
            else:
                v = judge.judge(q["question"], q["reference_answer"], [f["fact"] for f in q["required_facts"]],
                                le.clean_for_grading(r["answer"]))
                mine[k] = {**v, "declined": False}
            out_path.parent.mkdir(parents=True, exist_ok=True)
            le.save_checkpoint(out_path, mine)
            print(f"  [{n}/{len(todo)}] {k} lexical={int(r['strict'])} judge={int(mine[k]['correct'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

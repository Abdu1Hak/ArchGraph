"""Record the demo: run each question in demo/questions.json through the real API in live mode and save the exact
/query response, plus the static endpoints the UI reads (/ui-config, /examples, /corpus, /graph/full).

    python -m demo.record --key-index 5        # GEMINI_API_KEY_6; about 5 requests per question
Resumable: questions already saved in demo/site/data/ are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "demo" / "site" / "data"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-index", type=int, default=5, help="0-based index into GEMINI_API_KEY, _2, ... (5 = key 6)")
    args = ap.parse_args()
    from src.evaluation.api_keys import load_keys

    os.environ["GEMINI_KEY_INDEX"] = str(args.key_index + 1)      # see Settings.model_post_init
    from fastapi.testclient import TestClient
    from src.api.main import create_app
    from src.config import settings

    settings.reload()
    assert settings.gemini_api_key == load_keys()[args.key_index]
    client = TestClient(create_app())
    DATA.mkdir(parents=True, exist_ok=True)
    qs = json.loads((ROOT / "demo" / "questions.json").read_text(encoding="utf-8"))
    for q in qs:
        out = DATA / f"{q['id']}.json"
        if out.exists():
            continue
        t0 = time.perf_counter()
        for attempt in range(4):          # Gemini 503 "high demand" is transient: retry the whole question
            try:
                r = client.post("/query", json={"question": q["question"], "mode": "live"})
                if r.status_code == 200:
                    break
                print(f"{q['id']} HTTP {r.status_code}, retrying", flush=True)
            except Exception as exc:      # noqa: BLE001 - recorder only
                print(f"{q['id']} {type(exc).__name__}, retrying", flush=True)
            time.sleep(20)
        else:
            print(f"{q['id']} skipped after 4 attempts", flush=True)
            continue
        out.write_text(json.dumps(r.json(), ensure_ascii=False), encoding="utf-8")
        print(f"{q['id']} {time.perf_counter() - t0:5.1f}s  {r.json()['answer'][:90]!r}", flush=True)
    # Static endpoints (no Gemini calls)
    (DATA / "examples.json").write_text(json.dumps(
        [{"id": q["id"], "tag": q["tag"], "label": q["label"], "question": q["question"]} for q in qs], ensure_ascii=False), encoding="utf-8")
    cfg = client.get("/ui-config").json()
    cfg.update({"modes": [{"id": "live", "label": "Recorded live runs"}], "default_mode": "live",
                "generation_models": [settings.generation_model]})
    (DATA / "ui-config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (DATA / "corpus.json").write_text(json.dumps(client.get("/corpus").json(), ensure_ascii=False), encoding="utf-8")
    for chunks in ("false", "true"):
        g = client.get("/graph/full", params={"include_chunks": chunks, "mode": "live"}).json()
        (DATA / f"graph_full_{chunks}.json").write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
    (DATA / "meta.json").write_text(json.dumps({"recorded_at": datetime.now(timezone.utc).isoformat(),
                                                "model": settings.generation_model}), encoding="utf-8")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

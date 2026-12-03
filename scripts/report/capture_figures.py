"""Capture README figures from the running ArchGraph-RAG UI.

Drives the real web UI with a headless browser, asks each benchmark question,
and screenshots the answer card, the retrieval-flow panel and the graph panel
at full height. The raw /query response is saved next to the images so every
figure can be traced back to the exact run that produced it.

Requirements (dev only, not needed to run the app):
    pip install playwright
    # Uses the locally installed Microsoft Edge, so no browser download is needed.
    # On machines without Edge: python -m playwright install chromium, then pass --browser chromium

Usage (server must be running in live mode on --base-url):
    python -m scripts.report.capture_figures
    python -m scripts.report.capture_figures --only L10 --base-url http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_FILE = ROOT / "data" / "benchmark" / "legacy" / "live_35p_eval_24.json"
OUT_DIR = ROOT / "docs" / "figures"  # overridable with --out-dir

# qid -> which extra views to capture beyond the default answer / flow / graph set.
TARGETS: dict[str, set[str]] = {
    "L10": {"flow_full", "graph_full", "answer_cite", "flow_stages"},  # three-hop win, main example
    "L05": set(),                                                       # two-hop lineage
    "L17": set(),                                                       # aggregation failure
    "L21": set(),                                                       # refusal short-circuit
}
# UI sample-question ids (served by /examples) used to show the flow patterns the benchmark never hit.
EXAMPLE_TARGETS = ["norm-placement", "vector-fast"]

# Hide UI chrome that is not part of the figure (floating composer, ambient glow, sidebar toggle).
CAPTURE_CSS = """
#composer, .ambient, #sb-open, #status { display: none !important; }
html, body { scroll-behavior: auto !important; }
"""

# Groups of top-level #flow children that form one readable stage crop each.
STAGE_SCRIPT = """
() => {
  const flow = document.getElementById('flow');
  const kids = [...flow.children].filter((c) => !c.classList.contains('flow-arrows'));
  const box = (els) => {
    const rs = els.filter(Boolean).map((e) => e.getBoundingClientRect());
    if (!rs.length) return null;
    const fr = flow.getBoundingClientRect();
    const top = Math.min(...rs.map((r) => r.top)), bottom = Math.max(...rs.map((r) => r.bottom));
    return { x: fr.left + window.scrollX, y: top + window.scrollY - 14, width: fr.width, height: bottom - top + 28 };
  };
  const byId = (id) => kids.find((k) => k.id === id || k.querySelector('#' + id));
  const lanes = kids.find((k) => k.classList.contains('lanes'));
  const gap = kids.find((k) => k.classList.contains('gap-row')) || byId('f-gap');
  return {
    '1_query_router': box([byId('f-query'), byId('f-router')]),
    '2_lanes': box([lanes]),
    '3_gap_context': box([gap, byId('f-context')]),
    '4_generator': box([byId('f-gen')]),
  };
}
"""


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_questions() -> dict[str, str]:
    data = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    return {q["id"]: q["question"] for q in data["questions"]}


def load_examples(base_url: str) -> dict[str, str]:
    import urllib.request

    with urllib.request.urlopen(f"{base_url}/examples", timeout=10) as r:
        return {f"ex_{e['id'].replace('-', '_')}": e["question"] for e in json.loads(r.read())}


def capture(page, base_url: str, qid: str, question: str, extras: set[str], settle_s: float) -> dict:
    page.goto(base_url, wait_until="networkidle")
    page.wait_for_selector("#cards .card-q")

    page.fill("#question", question)
    with page.expect_response(lambda r: r.url.endswith("/query") and r.request.method == "POST", timeout=180_000) as resp_info:
        page.click("#send")
    resp = resp_info.value
    payload = resp.json()
    if not resp.ok:
        raise RuntimeError(f"{qid}: /query returned HTTP {resp.status}: {payload}")

    page.wait_for_function("!document.body.classList.contains('is-loading')", timeout=60_000)
    page.wait_for_selector("#flow .fnode")
    page.add_style_tag(content=CAPTURE_CSS)
    time.sleep(settle_s)  # let the force layout settle before fitting
    page.click("#fit")
    time.sleep(1.0)

    files: list[str] = []

    def shot(selector: str, name: str) -> None:
        path = OUT_DIR / f"{qid.lower()}_{name}.png"
        page.locator(selector).first.screenshot(path=str(path), animations="disabled")
        files.append(path.name)

    shot(".answer-card", "answer")
    shot(".graph-screen", "graph")
    shot(".funnel-screen", "flow")

    if "flow_stages" in extras:
        page.locator(".funnel-screen").scroll_into_view_if_needed()
        boxes = page.evaluate(STAGE_SCRIPT)
        for stage, clip in boxes.items():
            if not clip:
                continue
            path = OUT_DIR / f"{qid.lower()}_flow_{stage}.png"
            page.screenshot(path=str(path), clip=clip, full_page=True, animations="disabled")
            files.append(path.name)

    if "flow_full" in extras:
        page.click("#flow-view button[data-flow-view='full']")
        time.sleep(1.0)
        shot(".funnel-screen", "flow_full")
        page.click("#flow-view button[data-flow-view='trace']")
        time.sleep(0.5)

    if "graph_full" in extras:
        page.click("#graph-view button[data-view='full']")
        time.sleep(settle_s + 2)
        page.click("#fit")
        time.sleep(1.0)
        shot(".graph-screen", "graph_full")
        page.click("#graph-view button[data-view='search']")
        time.sleep(1.0)

    if "answer_cite" in extras and page.locator("#answer .cite").count():
        page.locator("#answer .cite").first.click()
        page.wait_for_selector("#cite-pop:not([hidden])", timeout=10_000)
        time.sleep(0.5)
        shot(".answer-card", "answer_cite")

    trace_path = OUT_DIR / f"{qid.lower()}_response.json"
    trace_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    files.append(trace_path.name)
    fp = (payload.get("pipeline_trace") or {}).get("flow_pattern") or {}
    return {"qid": qid, "question": question, "flow_pattern": fp.get("label"), "files": files}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--only", nargs="*", help="Subset of question IDs, e.g. L10 L21")
    ap.add_argument("--browser", default="msedge", choices=["msedge", "chrome", "chromium"])
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--scale", type=float, default=2.0, help="Device scale factor (2 = retina-sharp)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Write figures here instead of docs/figures")
    ap.add_argument("--settle", type=float, default=4.0, help="Seconds to let the graph layout settle")
    args = ap.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright is not installed: pip install playwright", file=sys.stderr)
        return 1

    global OUT_DIR
    if args.out_dir:
        OUT_DIR = args.out_dir.resolve()
    questions = load_questions()
    examples = load_examples(args.base_url)
    questions.update(examples)
    default_ids = list(TARGETS) + [f"ex_{e.replace('-', '_')}" for e in EXAMPLE_TARGETS]
    qids = args.only or default_ids
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": git_commit(),
        "base_url": args.base_url,
        "viewport_width": args.width,
        "device_scale_factor": args.scale,
        "captures": [],
    }

    with sync_playwright() as p:
        launch = {"headless": True}
        if args.browser != "chromium":
            launch["channel"] = args.browser
        browser = p.chromium.launch(**launch)
        ctx = browser.new_context(viewport={"width": args.width, "height": 1000}, device_scale_factor=args.scale,
                                  color_scheme="dark")
        page = ctx.new_page()
        for qid in qids:
            print(f"[{qid}] {questions[qid][:90]}...", flush=True)
            rec = capture(page, args.base_url, qid, questions[qid], TARGETS.get(qid, set()), args.settle)
            print(f"    pattern: {rec['flow_pattern']}  ->  {', '.join(rec['files'])}", flush=True)
            manifest["captures"].append(rec)
        browser.close()

    manifest_path = OUT_DIR / "manifest.json"
    if args.only and manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        keep = [c for c in old.get("captures", []) if c["qid"] not in set(qids)]
        manifest["captures"] = keep + manifest["captures"]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

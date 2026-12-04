"""Build the static demo site in demo/site/ from the app's UI (src/api/static) and the recordings in demo/site/data/.

    python -m demo.build_site
    python -m http.server 8080 --directory demo/site     # preview at http://127.0.0.1:8080
The result is plain static files: deploy demo/site/ to Vercel, Netlify or GitHub Pages.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "api" / "static"
SITE = ROOT / "demo" / "site"

BANNER = (
    '<div class="demo-banner"><span class="long">Demo: 15 recorded live runs of ArchGraph ({model}, final configuration). '
    'Pick an example question, beginner to advanced. </span><span class="short">Demo: 15 recorded ArchGraph runs. </span>'
    '<a href="https://github.com/Abdu1Hak/ArchGraph-RAG" target="_blank" rel="noopener">Source &amp; benchmark</a></div>'
)


def main() -> int:
    data = SITE / "data"
    needed = ["examples.json", "ui-config.json", "corpus.json", "graph_full_false.json", "graph_full_true.json"]
    missing = [n for n in needed if not (data / n).exists()]
    if missing:
        raise SystemExit(f"missing recordings {missing}: run `python -m demo.record` first")
    ids = [e["id"] for e in json.loads((data / "examples.json").read_text(encoding="utf-8"))]
    absent = [i for i in ids if not (data / f"{i}.json").exists()]
    if absent:
        print(f"warning: no recording for {absent}; those example cards will show the demo notice")
    model = json.loads((data / "meta.json").read_text(encoding="utf-8")).get("model", "Gemini") if (data / "meta.json").exists() else "Gemini"

    static = SITE / "static"
    if static.exists():
        shutil.rmtree(static)
    shutil.copytree(SRC, static, ignore=shutil.ignore_patterns("*.map"))
    shutil.copy2(ROOT / "demo" / "demo.js", static / "demo.js")
    shutil.copy2(ROOT / "demo" / "demo.css", static / "demo.css")

    html = (SRC / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/static/', 'href="static/').replace('src="/static/', 'src="static/')
    # Version the demo files by content, so a rebuild always reaches browsers that cached an older copy.
    import hashlib
    ver = hashlib.sha1((ROOT / "demo" / "demo.js").read_bytes() + (ROOT / "demo" / "demo.css").read_bytes()).hexdigest()[:8]
    html = re.sub(r'(<script src="static/core\.js[^"]*"></script>)', rf'<script src="static/demo.js?v={ver}"></script>\n\1', html, count=1)
    html = html.replace("</head>", '<link rel="stylesheet" href="static/demo.css?v=' + ver + '">\n</head>', 1)
    html = re.sub(r"(<body[^>]*>)", r"\1\n" + BANNER.format(model=model), html, count=1)
    (SITE / "index.html").write_text(html, encoding="utf-8")
    (SITE / ".vercelignore").write_text(".env*\n.vercel\n", encoding="utf-8")       # never upload pulled env files
    (SITE / ".nojekyll").write_text("", encoding="utf-8")                      # GitHub Pages: serve as-is
    # Plain static site: override any framework preset on the Vercel project (e.g. FastAPI) and skip install/build.
    (SITE / "vercel.json").write_text(json.dumps({"framework": None, "installCommand": "", "buildCommand": "",
                                                  "outputDirectory": ".", "cleanUrls": True, "headers": [
        {"source": "/data/(.*)", "headers": [{"key": "Cache-Control", "value": "public, max-age=3600"}]}]}, indent=2),
        encoding="utf-8")
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file()) / 1e6
    print(f"built {SITE} ({len(ids) - len(absent)}/{len(ids)} recordings, {size:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

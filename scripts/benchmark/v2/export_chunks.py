"""Export the indexed chunk text for blind benchmark drafting.

Writes one Markdown file per corpus pillar to data/benchmark/v2/chunks/. Only text-side fields are
exported (chunk_id, paper title, year, section, raw text). Graph-derived fields such as entity_ids
are left out on purpose so question drafting cannot follow the knowledge graph.

Usage:
    python -m scripts.benchmark.v2.export_chunks
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import psycopg

from src.config import settings

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "benchmark" / "v2" / "chunks"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(settings.postgres_dsn) as conn:
        rows = conn.execute(
            "SELECT chunk_id, paper_id, paper_title, pub_year, pillar, section_path, raw_text "
            "FROM chunks ORDER BY pillar, paper_id, chunk_id"
        ).fetchall()
    by_pillar: dict[str, list] = defaultdict(list)
    for r in rows:
        by_pillar[r[4]].append(r)
    index = {}
    for pillar, items in by_pillar.items():
        lines = [f"# Pillar: {pillar}\n"]
        for chunk_id, paper_id, title, year, _, section, text in items:
            lines.append(f"\n## [{chunk_id}]\nPaper: {title} ({year}) | Section: {section}\n\n{text.strip()}\n")
        path = OUT / f"{pillar}.md"
        path.write_text("".join(lines), encoding="utf-8")
        index[pillar] = {"file": path.name, "chunks": len(items), "papers": sorted({i[1] for i in items})}
    (OUT / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(json.dumps({k: (v["chunks"], len(v["papers"])) for k, v in index.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

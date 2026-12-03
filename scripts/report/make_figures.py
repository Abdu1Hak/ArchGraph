"""Generate README benchmark figures and paired statistics from the live 4-way run.

Reads data/benchmark/legacy/live_35p_results.json (read-only) and writes:
    docs/figures/bench_strata.png          strict accuracy per question type, 4 systems
    docs/figures/bench_cost_accuracy.png   strict accuracy vs projected $/1K queries
    docs/figures/bench_per_question.png    24 x 4 pass/fail matrix
    docs/figures/bench_stats.json          Wilson 95% CIs and exact McNemar tests vs ArchGraph-RAG

Usage:
    python -m scripts.report.make_figures
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.evaluation.stats import mcnemar_exact, wilson

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data" / "benchmark" / "legacy" / "live_35p_results.json"
OUT = ROOT / "docs" / "figures"

SYSTEMS = [
    ("S1_HYBRID", "Hybrid RAG (k=6)", "#64748b"),
    ("S2_HIPPORAG2", "HippoRAG 2", "#a78bfa"),
    ("S3_REACT", "ReAct agent", "#f59e0b"),
    ("S4_ARCHGRAPH", "ArchGraph-RAG", "#10d9a0"),
]
STRATA = [
    ("single_hop", "Single-hop"),
    ("two_hop_frontier", "Two-hop"),
    ("three_hop_cross_pillar", "Three-hop\ncross-paper"),
    ("implicit_bridge", "Implicit\nbridge"),
    ("aggregation_caveat", "Aggregation /\ncaveat"),
    ("out_of_scope", "Out-of-scope"),
]

# Palette matches the web UI so screenshots and charts read as one report.
BG, PANEL, GRID, TEXT, MUTED = "#0c0f15", "#161a22", "#2a2f3a", "#e6e9ef", "#8b93a4"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.titleweight": "bold",
})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs b (only A passed) and c (only B passed)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load():
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = {sid: {q["qid"]: q for q in data["systems"][sid]["per_question"]} for sid, _, _ in SYSTEMS}
    summaries = {sid: data["systems"][sid]["summary"] for sid, _, _ in SYSTEMS}
    qids = sorted(rows["S4_ARCHGRAPH"])
    return rows, summaries, qids


def fig_strata(summaries) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=200)
    width = 0.2
    for i, (sid, label, color) in enumerate(SYSTEMS):
        vals = [summaries[sid]["strict_by_stratum"].get(key, 0.0) for key, _ in STRATA]
        xs = [j + (i - 1.5) * width for j in range(len(STRATA))]
        ax.bar(xs, vals, width * 0.92, label=label, color=color, zorder=3)
    ax.set_xticks(range(len(STRATA)), [lbl for _, lbl in STRATA])
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Strict pass rate (%)")
    ax.grid(axis="y", zorder=0)
    ax.set_title("Strict pass rate by question type (n = 4 per type, one question = 25 points)", loc="left", fontsize=11.5)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "bench_strata.png")
    plt.close(fig)


def fig_cost_accuracy(summaries, rows, qids) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    for sid, label, color in SYSTEMS:
        s = summaries[sid]
        k = sum(int(rows[sid][q]["strict"] >= 1.0) for q in qids)
        lo, hi = wilson(k, len(qids))
        x, y = s["projected_usd_per_1k_queries"], s["strict_overall"]
        ax.errorbar(x, y, yerr=[[y - lo * 100], [hi * 100 - y]], fmt="o", color=color, ms=9, capsize=4,
                    elinewidth=1.4, zorder=3,
                    label=f"{label}: ${x:.2f} · {s['avg_llm_calls']:.2f} calls · p50 {s['active_latency_p50_s']:.1f} s")
    ax.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.6, labelcolor=TEXT)
    ax.set_xlabel("Projected cost, USD per 1K queries (from measured tokens)")
    ax.set_ylabel("Strict pass rate (%)")
    ax.set_xlim(6.0, 8.6)
    ax.set_ylim(40, 102)
    ax.grid(zorder=0)
    ax.set_title("Accuracy vs cost (error bars: Wilson 95% CI, n = 24)", loc="left", fontsize=11.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "bench_cost_accuracy.png")
    plt.close(fig)


def fig_per_question(rows, qids) -> None:
    matrix = [[(1 if rows[sid][q]["strict"] >= 1.0 else 0) for q in qids] for sid, _, _ in SYSTEMS]
    fig, ax = plt.subplots(figsize=(11, 2.9), dpi=200)
    ax.imshow(matrix, cmap=ListedColormap(["#7f1d1d", "#065f46"]), aspect="auto", vmin=0, vmax=1)
    ax.set_yticks(range(len(SYSTEMS)), [lbl for _, lbl, _ in SYSTEMS])
    ax.set_xticks(range(len(qids)), qids, fontsize=8.5)
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            ax.text(j, i, "✓" if v else "✗", ha="center", va="center", fontsize=9, color=TEXT)
    stratum_of = {q: rows["S4_ARCHGRAPH"][q]["stratum"] for q in qids}
    edges = [j for j in range(1, len(qids)) if stratum_of[qids[j]] != stratum_of[qids[j - 1]]]
    for e in edges:
        ax.axvline(e - 0.5, color=BG, lw=3)
    starts = [0] + edges
    ends = edges + [len(qids)]
    names = dict(STRATA)
    for s, e in zip(starts, ends):
        ax.text((s + e - 1) / 2, -0.85, names[stratum_of[qids[s]]].replace("\n", " "), ha="center",
                va="bottom", fontsize=8.5, color=MUTED)
    ax.set_ylim(len(SYSTEMS) - 0.5, -1.0)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "bench_per_question.png")
    plt.close(fig)


def stats(rows, qids) -> dict:
    out = {"source": str(RESULTS.relative_to(ROOT)).replace("\\", "/"), "n_questions": len(qids), "systems": {}, "vs_archgraph": {}}
    ours = {q: rows["S4_ARCHGRAPH"][q]["strict"] >= 1.0 for q in qids}
    for sid, label, _ in SYSTEMS:
        passed = {q: rows[sid][q]["strict"] >= 1.0 for q in qids}
        k = sum(passed.values())
        lo, hi = wilson(k, len(qids))
        out["systems"][label] = {"passed": k, "strict_pct": round(100 * k / len(qids), 1),
                                 "wilson95_pct": [round(100 * lo, 1), round(100 * hi, 1)]}
        if sid != "S4_ARCHGRAPH":
            b = sum(ours[q] and not passed[q] for q in qids)
            c = sum(passed[q] and not ours[q] for q in qids)
            out["vs_archgraph"][label] = {
                "only_archgraph_passed": b, "only_baseline_passed": c,
                "only_archgraph_qids": [q for q in qids if ours[q] and not passed[q]],
                "only_baseline_qids": [q for q in qids if passed[q] and not ours[q]],
                "mcnemar_exact_p": round(mcnemar_exact(b, c), 3),
            }
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, summaries, qids = load()
    fig_strata(summaries)
    fig_cost_accuracy(summaries, rows, qids)
    fig_per_question(rows, qids)
    st = stats(rows, qids)
    (OUT / "bench_stats.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    print(json.dumps(st, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

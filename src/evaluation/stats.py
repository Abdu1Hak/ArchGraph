"""Small statistics helpers for benchmark reports: Wilson interval, exact McNemar test, paired bootstrap."""

from __future__ import annotations

import math
import random
import statistics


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


def paired_bootstrap(vals_a: list[float], vals_b: list[float], n: int = 10000, seed: int = 1) -> tuple[float, float, float]:
    rng = random.Random(seed)
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    m = statistics.mean(diffs)
    samples = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return m, samples[int(0.025 * n)], samples[int(0.975 * n)]

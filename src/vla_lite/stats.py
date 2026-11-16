"""Success-rate statistics."""

import math


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default).

    Unlike the normal approximation it stays inside [0, 1] and behaves at 0% / 100%,
    which LIBERO per-task success rates often hit.
    """
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def rate_summary(successes: int, n: int) -> dict:
    lo, hi = wilson_ci(successes, n)
    return {
        "successes": successes,
        "n": n,
        "rate": successes / n if n else 0.0,
        "ci95": [lo, hi],
    }


def paired_compare(a: list[bool], b: list[bool]) -> dict:
    """Paired comparison of two conditions run on the same episodes (exact McNemar test).

    Only discordant pairs carry information: episodes where exactly one condition succeeds.
    Under H0 (no difference) each discordant pair is a fair coin flip.
    """
    assert len(a) == len(b)
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n = only_a + only_b
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {
        "n": len(a),
        "both": sum(x and y for x, y in zip(a, b, strict=True)),
        "only_a": only_a,
        "only_b": only_b,
        "neither": sum(not x and not y for x, y in zip(a, b, strict=True)),
        "p_value": p,
    }

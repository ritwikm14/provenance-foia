"""Metrics with bootstrap confidence intervals.

Every headline number is reported as a mean over test items with a 95% percentile
bootstrap interval, and comparisons between two systems use a paired bootstrap over the
same items, so a difference is only called real when its interval excludes zero.
"""

from collections.abc import Sequence

import numpy as np


def rank_of(gold: set[str], ranked: Sequence[str]) -> int | None:
    """1-based rank of the first relevant id, or None if absent."""
    for i, item in enumerate(ranked, 1):
        if item in gold:
            return i
    return None


def hit_at(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(rank: int | None, k: int = 10) -> float:
    return 1.0 / rank if rank is not None and rank <= k else 0.0


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(mean, low, high) with a percentile bootstrap interval."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_diff_ci(
    a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of (a - b) over the same items, with a bootstrap interval."""
    a_, b_ = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a_.shape != b_.shape:
        raise ValueError("paired comparison needs the same items in the same order")
    return bootstrap_ci(a_ - b_, n_boot=n_boot, seed=seed)


def fmt_ci(mean: float, lo: float, hi: float, pct: bool = True) -> str:
    if pct:
        return f"{100 * mean:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"

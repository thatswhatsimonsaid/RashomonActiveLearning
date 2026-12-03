"""Paired Student-t intervals. An interval that contains zero is not equivalence."""

from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t


def interval(values):
    sample = np.asarray(list(values), dtype=float)
    sample = sample[np.isfinite(sample)]
    n = int(sample.size)
    if n == 0:
        return {"n": 0, "mean": None, "low": None, "high": None, "contains_zero": None}
    mean = float(sample.mean())
    if n < 2:
        return {"n": n, "mean": mean, "low": None, "high": None, "contains_zero": None}
    scale = float(student_t.ppf(0.975, n - 1) * sample.std(ddof=1) / np.sqrt(n))
    low = mean - scale
    high = mean + scale
    return {
        "n": n,
        "mean": mean,
        "low": low,
        "high": high,
        "contains_zero": bool(low <= 0.0 <= high),
    }


def paired(left, right):
    return interval(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))

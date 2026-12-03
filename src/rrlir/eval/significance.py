"""Paired randomisation (sign-flip) test on per-query metric values."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def paired_randomisation_test(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    n_permutations: int = 10000,
    seed: int = 13,
) -> dict:
    """Two-sided p-value for the mean per-query difference A - B over shared query ids.

    Each permutation flips the sign of each per-query difference independently with probability 1/2.
    The p-value is (count + 1) / (n_permutations + 1).
    """
    qids = sorted(set(scores_a) & set(scores_b))
    if not qids:
        raise ValueError("no shared queries to compare")
    diffs = np.array([scores_a[q] - scores_b[q] for q in qids], dtype=np.float64)
    observed = abs(diffs.mean())
    rng = np.random.default_rng(seed)
    count = 0
    chunk = 1000
    for start in range(0, n_permutations, chunk):
        m = min(chunk, n_permutations - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(m, len(diffs)))
        permuted = np.abs((signs * diffs).mean(axis=1))
        count += int(np.sum(permuted >= observed - 1e-12))
    return {
        "mean_diff": float(diffs.mean()),
        "p_value": (count + 1) / (n_permutations + 1),
        "n_queries": len(qids),
        "n_permutations": n_permutations,
    }

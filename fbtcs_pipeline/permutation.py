"""Whole-pipeline label permutation testing, exact CIs, and BH-FDR control.

Every permutation shuffles outcome labels across the entire nested CV pipeline
(including fold-local imputation, scaling, optional feature screening, and
hyperparameter selection) so the null distribution accounts for full modeling
degrees of freedom.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.stats import beta as beta_dist


@dataclass(frozen=True)
class PermutationResult:
    """Summary of an end-to-end label permutation test."""

    observed_auc: float
    k_exceed: int
    n_permutations: int
    p_value: float
    ci95_low: float
    ci95_high: float
    null_mean: float
    null_sd: float
    escalated_to: int | None = None


def exact_permutation_p(k_exceed: int, n_permutations: int) -> float:
    """Phipson-Smyth exact permutation p-value: (k + 1) / (B + 1)."""
    return float((k_exceed + 1) / (n_permutations + 1))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval for k / n."""
    if n <= 0:
        return (0.0, 1.0)
    low = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (low, high)


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg adjusted q-values preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        rank = idx + 1
        val = min(running_min, ranked[idx] * m / float(rank))
        running_min = val
        q_ranked[idx] = val
    q = np.empty(m, dtype=np.float64)
    q[order] = np.clip(q_ranked, 0.0, 1.0)
    return [float(v) for v in q]


def run_label_permutations(
    y: np.ndarray,
    observed_auc: float,
    eval_fn: Callable[[np.ndarray, int], float],
    n_permutations: int = 1000,
    seed: int = 20261223,
    escalate_to: int | None = None,
    alpha: float = 0.05,
    tie_tol: float = 1e-12,
) -> PermutationResult:
    """Run whole-pipeline label permutations with optional tail escalation.

    Parameters
    ----------
    y:
        Observed integer class labels.
    observed_auc:
        Observed nested-CV ROC AUC (or macro OvR ROC AUC).
    eval_fn:
        Callable taking ``(y_permuted, perm_seed)`` and returning the scalar
        nested-CV AUC from running the full pipeline on the permuted labels.
    n_permutations:
        Initial permutation count (default 1,000).
    escalate_to:
        Optional larger total permutation count (e.g., 5,000). If set and the
        initial 95% exact Clopper-Pearson CI overlaps ``alpha`` (0.05), the test
        continues seamlessly up to ``escalate_to`` total permutations.
    """
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)

    null_aucs: list[float] = []
    k_exceed = 0
    for b in range(n_permutations):
        y_perm = rng.permutation(y)
        perm_seed = seed + 100_003 + b * 19
        auc_perm = float(eval_fn(y_perm, perm_seed))
        null_aucs.append(auc_perm)
        if auc_perm >= observed_auc - tie_tol:
            k_exceed += 1

    ci_low, ci_high = clopper_pearson_ci(k_exceed, n_permutations, alpha=alpha)
    final_escalated: int | None = None

    if escalate_to is not None and escalate_to > n_permutations:
        if ci_low <= alpha <= ci_high:
            final_escalated = int(escalate_to)
            for b in range(n_permutations, escalate_to):
                y_perm = rng.permutation(y)
                perm_seed = seed + 100_003 + b * 19
                auc_perm = float(eval_fn(y_perm, perm_seed))
                null_aucs.append(auc_perm)
                if auc_perm >= observed_auc - tie_tol:
                    k_exceed += 1
            ci_low, ci_high = clopper_pearson_ci(k_exceed, escalate_to, alpha=alpha)

    total_b = len(null_aucs)
    return PermutationResult(
        observed_auc=float(observed_auc),
        k_exceed=int(k_exceed),
        n_permutations=int(total_b),
        p_value=exact_permutation_p(k_exceed, total_b),
        ci95_low=ci_low,
        ci95_high=ci_high,
        null_mean=float(np.mean(null_aucs)) if null_aucs else 0.0,
        null_sd=float(np.std(null_aucs, ddof=1)) if len(null_aucs) > 1 else 0.0,
        escalated_to=final_escalated,
    )

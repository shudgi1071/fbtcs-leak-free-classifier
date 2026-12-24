"""Gated out-of-fold TreeSHAP ranking for shallow regularized XGBoost.

Policy:
- Out-of-fold SHAP rankings are computed only when the model's whole-pipeline
  permutation p-value satisfies p < 0.05.
- Every output record explicitly stores both ``perm_p_value`` and ``fdr_q_value``
  (when available) so nominal-only signals that fail Benjamini-Hochberg FDR
  correction are tagged as ``EXPLORATORY_FDR_NULL`` rather than validated.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import shap


def compute_gated_oof_shap(
    shap_items: Sequence[dict[str, Any]],
    feature_names: Sequence[str],
    perm_p_value: float,
    fdr_q_value: float | None = None,
    gate_alpha: float = 0.05,
    top_n: int = 15,
) -> dict[str, Any]:
    """Compute mean |SHAP| rankings across outer test folds if permutation p < gate_alpha."""
    if perm_p_value >= gate_alpha:
        return {
            "status": "SKIPPED_GATE_NOT_MET",
            "perm_p_value": float(perm_p_value),
            "fdr_q_value": None if fdr_q_value is None else float(fdr_q_value),
            "gate_alpha": float(gate_alpha),
            "top_features": [],
        }

    abs_sums = np.zeros(len(feature_names), dtype=np.float64)
    n_rows_total = 0

    for item in shap_items:
        booster = item["booster"]
        X_eval = item["X_eval_imputed"]
        explainer = shap.TreeExplainer(booster)
        sv = explainer.shap_values(X_eval)

        if isinstance(sv, list):
            # Multiclass list of (n_samples, n_features) arrays.
            fold_abs = np.mean([np.abs(arr) for arr in sv], axis=0)
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                # Newer SHAP multiclass output shape: (n_samples, n_features, n_classes)
                fold_abs = np.mean(np.abs(arr), axis=2)
            else:
                fold_abs = np.abs(arr)

        abs_sums += np.sum(fold_abs, axis=0)
        n_rows_total += fold_abs.shape[0]

    mean_abs = abs_sums / float(max(n_rows_total, 1))
    order = np.argsort(mean_abs)[::-1][:top_n]
    top_features = [
        {"feature": str(feature_names[i]), "mean_abs_shap": float(mean_abs[i])}
        for i in order
    ]

    if fdr_q_value is not None and fdr_q_value < gate_alpha:
        status = "COMPUTED_FDR_SURVIVOR"
    else:
        status = "EXPLORATORY_FDR_NULL"

    return {
        "status": status,
        "perm_p_value": float(perm_p_value),
        "fdr_q_value": None if fdr_q_value is None else float(fdr_q_value),
        "gate_alpha": float(gate_alpha),
        "n_oof_evaluations": int(n_rows_total),
        "top_features": top_features,
    }

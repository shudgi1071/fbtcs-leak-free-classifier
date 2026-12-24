"""Repeated stratified nested cross-validation with strict inner-fold isolation.

Primary design (2026-12-23):
    20 repeats of 5-fold outer by 4-fold inner stratified nested CV
    (100 outer test folds total per model). Five outer folds were chosen
    over 10-fold CV because 10 folds place roughly 1.5 Remote patients in
    each RTLE three-group test fold and give a large single-pair AUC step size.

Optional parity check:
    10-fold outer by 5-fold inner stratified nested CV on pooled TLE binary
    for direct comparison against the retired 10x5 nested SVM baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .models import (
    LOGREG_C_GRID,
    XGB_PARAM_GRID,
    count_booster_splits,
    fit_predict_xgb_dmatrix,
    make_logreg_pipeline,
)


@dataclass
class NestedCVResult:
    """Summary metrics and optional out-of-fold predictions from nested CV."""

    auc_mean: float
    auc_sd: float
    auc_per_repeat: list[float]
    brier_mean: float
    brier_skill_score: float
    balanced_accuracy: float
    mean_splits_per_fold: float | None = None
    oof_probs: np.ndarray | None = None
    oof_shap_items: list[dict[str, Any]] | None = None


def compute_multiclass_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    """Compute multiclass (or binary) Brier score across all classes."""
    one_hot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_auc_score(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    """Compute ROC AUC (binary) or macro one-vs-rest ROC AUC (multiclass)."""
    if n_classes == 2:
        return float(roc_auc_score(y_true, probs[:, 1]))
    return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))


def _reference_brier(y_true: np.ndarray, n_classes: int) -> float:
    priors = np.bincount(y_true, minlength=n_classes) / float(len(y_true))
    ref_probs = np.tile(priors, (len(y_true), 1))
    return compute_multiclass_brier(y_true, ref_probs, n_classes)


def run_nested_cv_logreg(
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 20,
    outer_splits: int = 5,
    inner_splits: int = 4,
    c_grid: tuple[float, ...] = LOGREG_C_GRID,
    seed: int = 20261223,
    keep_oof: bool = False,
) -> NestedCVResult:
    """Run repeated stratified nested CV for balanced L2 penalized logistic regression."""
    y = np.asarray(y, dtype=int)
    n_classes = int(len(np.unique(y)))
    n_samples = len(y)

    repeat_aucs: list[float] = []
    repeat_briers: list[float] = []
    repeat_baccs: list[float] = []
    oof_accum = np.zeros((n_samples, n_classes), dtype=np.float64) if keep_oof else None

    for rep in range(n_repeats):
        rep_seed = seed + rep * 1009
        outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=rep_seed)
        rep_probs = np.zeros((n_samples, n_classes), dtype=np.float64)

        for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y)):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te = X[te_idx]

            inner_cv = StratifiedKFold(
                n_splits=inner_splits, shuffle=True, random_state=rep_seed + fold_idx * 37
            )
            best_c = c_grid[0]
            best_score = -np.inf

            for c_val in c_grid:
                inner_probs = np.zeros((len(y_tr), n_classes), dtype=np.float64)
                for in_tr, in_va in inner_cv.split(X_tr, y_tr):
                    pipe = make_logreg_pipeline(c_val, n_classes, random_state=rep_seed)
                    pipe.fit(X_tr[in_tr], y_tr[in_tr])
                    inner_probs[in_va] = pipe.predict_proba(X_tr[in_va])
                score = compute_auc_score(y_tr, inner_probs, n_classes)
                if score > best_score:
                    best_score = score
                    best_c = c_val

            final_pipe = make_logreg_pipeline(best_c, n_classes, random_state=rep_seed)
            final_pipe.fit(X_tr, y_tr)
            rep_probs[te_idx] = final_pipe.predict_proba(X_te)

        repeat_aucs.append(compute_auc_score(y, rep_probs, n_classes))
        repeat_briers.append(compute_multiclass_brier(y, rep_probs, n_classes))
        repeat_baccs.append(float(balanced_accuracy_score(y, np.argmax(rep_probs, axis=1))))
        if oof_accum is not None:
            oof_accum += rep_probs

    ref_brier = _reference_brier(y, n_classes)
    brier_mean = float(np.mean(repeat_briers))
    bss = 1.0 - (brier_mean / ref_brier) if ref_brier > 0 else 0.0
    oof_probs = (oof_accum / float(n_repeats)) if oof_accum is not None else None

    return NestedCVResult(
        auc_mean=float(np.mean(repeat_aucs)),
        auc_sd=float(np.std(repeat_aucs, ddof=1)) if len(repeat_aucs) > 1 else 0.0,
        auc_per_repeat=repeat_aucs,
        brier_mean=brier_mean,
        brier_skill_score=float(bss),
        balanced_accuracy=float(np.mean(repeat_baccs)),
        oof_probs=oof_probs,
    )


def run_nested_cv_xgb(
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 20,
    outer_splits: int = 5,
    inner_splits: int = 4,
    param_grid: list[dict] | None = None,
    seed: int = 20261223,
    keep_oof: bool = False,
    capture_shap_models: bool = False,
    nthread: int = 1,
) -> NestedCVResult:
    """Run repeated stratified nested CV for shallow regularized XGBoost."""
    y = np.asarray(y, dtype=int)
    n_classes = int(len(np.unique(y)))
    n_samples = len(y)
    grid = XGB_PARAM_GRID if param_grid is None else param_grid

    repeat_aucs: list[float] = []
    repeat_briers: list[float] = []
    repeat_baccs: list[float] = []
    split_counts: list[int] = []
    oof_accum = np.zeros((n_samples, n_classes), dtype=np.float64) if keep_oof else None
    shap_items: list[dict[str, Any]] | None = [] if capture_shap_models else None

    for rep in range(n_repeats):
        rep_seed = seed + rep * 1009
        outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=rep_seed)
        rep_probs = np.zeros((n_samples, n_classes), dtype=np.float64)

        for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y)):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te = X[te_idx]

            inner_cv = StratifiedKFold(
                n_splits=inner_splits, shuffle=True, random_state=rep_seed + fold_idx * 37
            )
            best_params = grid[0]
            best_score = -np.inf

            for p_idx, params in enumerate(grid):
                inner_probs = np.zeros((len(y_tr), n_classes), dtype=np.float64)
                for in_tr, in_va in inner_cv.split(X_tr, y_tr):
                    va_probs, _, _ = fit_predict_xgb_dmatrix(
                        X_tr[in_tr],
                        y_tr[in_tr],
                        X_tr[in_va],
                        params=params,
                        n_classes=n_classes,
                        random_state=rep_seed + fold_idx * 17 + p_idx,
                        nthread=nthread,
                    )
                    inner_probs[in_va] = va_probs
                score = compute_auc_score(y_tr, inner_probs, n_classes)
                if score > best_score:
                    best_score = score
                    best_params = params

            te_probs, booster, imputer = fit_predict_xgb_dmatrix(
                X_tr,
                y_tr,
                X_te,
                params=best_params,
                n_classes=n_classes,
                random_state=rep_seed + fold_idx * 17,
                nthread=nthread,
            )
            rep_probs[te_idx] = te_probs
            split_counts.append(count_booster_splits(booster))

            if shap_items is not None:
                shap_items.append(
                    {
                        "booster": booster,
                        "X_eval_imputed": imputer.transform(X_te),
                        "te_idx": te_idx,
                    }
                )

        repeat_aucs.append(compute_auc_score(y, rep_probs, n_classes))
        repeat_briers.append(compute_multiclass_brier(y, rep_probs, n_classes))
        repeat_baccs.append(float(balanced_accuracy_score(y, np.argmax(rep_probs, axis=1))))
        if oof_accum is not None:
            oof_accum += rep_probs

    ref_brier = _reference_brier(y, n_classes)
    brier_mean = float(np.mean(repeat_briers))
    bss = 1.0 - (brier_mean / ref_brier) if ref_brier > 0 else 0.0
    oof_probs = (oof_accum / float(n_repeats)) if oof_accum is not None else None

    return NestedCVResult(
        auc_mean=float(np.mean(repeat_aucs)),
        auc_sd=float(np.std(repeat_aucs, ddof=1)) if len(repeat_aucs) > 1 else 0.0,
        auc_per_repeat=repeat_aucs,
        brier_mean=brier_mean,
        brier_skill_score=float(bss),
        balanced_accuracy=float(np.mean(repeat_baccs)),
        mean_splits_per_fold=float(np.mean(split_counts)) if split_counts else 0.0,
        oof_probs=oof_probs,
        oof_shap_items=shap_items,
    )

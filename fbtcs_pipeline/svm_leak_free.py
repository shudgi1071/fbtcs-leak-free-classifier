"""Leak-free balanced linear L2 squared-hinge SVM audit suite (2026-12-20).

Replaces the retired June 2026 SVM that pre-selected 21 connectivity features
using full-cohort SPSS rmMANOVA parameter estimates prior to cross-validation.

Every step sits strictly inside each training fold:
    1. Median imputation fitted on training fold only
    2. Z-score standardization fitted on training fold only
    3. Univariate ANOVA F-statistic top-k feature screening fitted on training fold only
    4. Inner-fold CV tuning over (k, C)
    5. Balanced primal L2 squared-hinge SVM (LinearSVC)
    6. Platt calibration (logistic regression on inner out-of-fold decision scores)

Implementation note:
    This portable review script uses scikit-learn's
    ``LinearSVC(loss="squared_hinge", dual=False, class_weight="balanced")``,
    which solves the same primal L2 squared-hinge objective as the Chapelle
    (2007) Newton solver used in the December 20, 2026 sandbox audit.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

_LOGREG_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters

DEFAULT_SVM_K_GRID: tuple[int, ...] = (5, 10, 20, 40, 216)
DEFAULT_SVM_C_GRID: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0)


@dataclass
class SVMNestedCVResult:
    """Summary metrics from repeated nested CV for the leak-free linear SVM."""

    auc_mean: float
    auc_sd: float
    auc_per_repeat: list[float]
    balanced_accuracy: float
    outer_splits: int
    inner_splits: int
    n_repeats: int


def _fit_fold_svm_with_platt(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    k: int,
    c_val: float,
    inner_splits: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit imputation, scaling, ANOVA top-k, LinearSVC, and Platt scaling strictly on X_tr."""
    p_total = X_tr.shape[1]
    k_eff = min(int(k), p_total)

    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=random_state)
    inner_scores = np.zeros(len(y_tr), dtype=np.float64)

    for in_tr, in_va in inner_cv.split(X_tr, y_tr):
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        sel = SelectKBest(score_func=f_classif, k=k_eff)

        X_it = imp.fit_transform(X_tr[in_tr])
        X_iv = imp.transform(X_tr[in_va])
        X_it = sc.fit_transform(X_it)
        X_iv = sc.transform(X_iv)
        X_it = sel.fit_transform(X_it, y_tr[in_tr])
        X_iv = sel.transform(X_iv)

        clf = LinearSVC(
            C=float(c_val),
            loss="squared_hinge",
            dual=False,
            class_weight="balanced",
            max_iter=5000,
            random_state=random_state,
        )
        clf.fit(X_it, y_tr[in_tr])
        inner_scores[in_va] = clf.decision_function(X_iv)

    # Platt calibration fitted on inner-fold out-of-fold decision scores.
    reg_kw = {"alpha": 1.0} if _LOGREG_HAS_ALPHA else {"C": 1.0}
    platt = LogisticRegression(**reg_kw, solver="lbfgs", max_iter=1000)
    platt.fit(inner_scores.reshape(-1, 1), y_tr)

    # Refit preprocessing + selector + SVM on full outer training fold.
    imp_f = SimpleImputer(strategy="median")
    sc_f = StandardScaler()
    sel_f = SelectKBest(score_func=f_classif, k=k_eff)

    X_tr_p = sel_f.fit_transform(sc_f.fit_transform(imp_f.fit_transform(X_tr)), y_tr)
    X_ev_p = sel_f.transform(sc_f.transform(imp_f.transform(X_ev)))

    clf_f = LinearSVC(
        C=float(c_val),
        loss="squared_hinge",
        dual=False,
        class_weight="balanced",
        max_iter=5000,
        random_state=random_state,
    )
    clf_f.fit(X_tr_p, y_tr)
    ev_scores = clf_f.decision_function(X_ev_p)
    ev_probs = platt.predict_proba(ev_scores.reshape(-1, 1))[:, 1]
    return inner_scores, ev_probs


def run_nested_cv_svm(
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 20,
    outer_splits: int = 10,
    inner_splits: int = 5,
    k_grid: Sequence[int] = DEFAULT_SVM_K_GRID,
    c_grid: Sequence[float] = DEFAULT_SVM_C_GRID,
    seed: int = 20261220,
) -> SVMNestedCVResult:
    """Run repeated stratified nested CV for the leak-free balanced linear SVM.

    Default ``10x5`` matches the December 20, 2026 audit rerun against the
    retired June 2026 SVM. Pass ``outer_splits=5, inner_splits=4`` for direct
    parity with the December 23, 2026 logistic regression and XGBoost suite.
    """
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) != 2:
        raise ValueError("Leak-free SVM audit supports binary FBTCS classification only.")

    p_total = X.shape[1]
    valid_k = sorted({min(int(k), p_total) for k in k_grid if k > 0})
    repeat_aucs: list[float] = []
    repeat_baccs: list[float] = []

    for rep in range(n_repeats):
        rep_seed = seed + rep * 1009
        outer_cv = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=rep_seed)
        rep_probs = np.zeros(len(y), dtype=np.float64)

        for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y)):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te = X[te_idx]

            best_auc = -np.inf
            best_pair = (valid_k[0], float(c_grid[0]))
            inner_cv = StratifiedKFold(
                n_splits=inner_splits, shuffle=True, random_state=rep_seed + fold_idx * 41
            )

            for k_val in valid_k:
                for c_val in c_grid:
                    in_scores = np.zeros(len(y_tr), dtype=np.float64)
                    for in_tr, in_va in inner_cv.split(X_tr, y_tr):
                        imp = SimpleImputer(strategy="median")
                        sc = StandardScaler()
                        sel = SelectKBest(score_func=f_classif, k=k_val)

                        X_it = sel.fit_transform(
                            sc.fit_transform(imp.fit_transform(X_tr[in_tr])), y_tr[in_tr]
                        )
                        X_iv = sel.transform(sc.transform(imp.transform(X_tr[in_va])))

                        clf = LinearSVC(
                            C=float(c_val),
                            loss="squared_hinge",
                            dual=False,
                            class_weight="balanced",
                            max_iter=5000,
                            random_state=rep_seed + fold_idx,
                        )
                        clf.fit(X_it, y_tr[in_tr])
                        in_scores[in_va] = clf.decision_function(X_iv)

                    score = float(roc_auc_score(y_tr, in_scores))
                    if score > best_auc:
                        best_auc = score
                        best_pair = (k_val, float(c_val))

            _, te_probs = _fit_fold_svm_with_platt(
                X_tr=X_tr,
                y_tr=y_tr,
                X_ev=X_te,
                k=best_pair[0],
                c_val=best_pair[1],
                inner_splits=inner_splits,
                random_state=rep_seed + fold_idx * 41,
            )
            rep_probs[te_idx] = te_probs

        repeat_aucs.append(float(roc_auc_score(y, rep_probs)))
        repeat_baccs.append(float(balanced_accuracy_score(y, (rep_probs >= 0.5).astype(int))))

    return SVMNestedCVResult(
        auc_mean=float(np.mean(repeat_aucs)),
        auc_sd=float(np.std(repeat_aucs, ddof=1)) if len(repeat_aucs) > 1 else 0.0,
        auc_per_repeat=repeat_aucs,
        balanced_accuracy=float(np.mean(repeat_baccs)),
        outer_splits=outer_splits,
        inner_splits=inner_splits,
        n_repeats=n_repeats,
    )

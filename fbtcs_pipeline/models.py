"""Model definitions for Tier 1 penalized logistic regression and Tier 2 XGBoost.

Tier 1 (main text):
    L2-penalized balanced logistic regression (binary or multiclass OvR).
    All imputation and z-score standardization sit inside the training fold.

Tier 2 (Supplement check):
    Shallow regularized XGBoost with normalized balanced sample weights
    (mean weight = 1.0) and ``min_child_weight = 4`` to prevent the zero-split
    collapse observed in smaller RTLE/LTLE binary folds when
    ``min_child_weight = 6`` exceeded the weighted positive-class Hessian sum.
"""

from __future__ import annotations

import inspect
from typing import Sequence

import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_LOGREG_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters

# Default hyperparameter grids used in the leak-free nested CV suite.
LOGREG_C_GRID: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0)

XGB_PARAM_GRID: list[dict] = [
    {"max_depth": 1, "min_child_weight": 4.0, "reg_lambda": 5.0, "learning_rate": 0.05, "n_estimators": 60},
    {"max_depth": 2, "min_child_weight": 4.0, "reg_lambda": 5.0, "learning_rate": 0.05, "n_estimators": 60},
    {"max_depth": 2, "min_child_weight": 4.0, "reg_lambda": 10.0, "learning_rate": 0.05, "n_estimators": 80},
]


def compute_normalized_balanced_weights(y: np.ndarray) -> np.ndarray:
    """Return balanced per-sample weights normalized to mean 1.0."""
    y = np.asarray(y, dtype=int)
    classes, counts = np.unique(y, return_counts=True)
    n = float(len(y))
    k = float(len(classes))
    class_weight = {c: n / (k * cnt) for c, cnt in zip(classes, counts)}
    w = np.array([class_weight[val] for val in y], dtype=np.float64)
    return w / np.mean(w)


def make_logreg_pipeline(c_value: float, n_classes: int, random_state: int = 42) -> Pipeline:
    """Build fold-local median-impute -> z-score -> balanced L2 logistic regression."""
    # scikit-learn >= 1.10 replaced C with alpha = 1 / C (same L2 objective).
    reg_kw = {"alpha": 1.0 / float(c_value)} if _LOGREG_HAS_ALPHA else {"C": float(c_value)}
    clf = LogisticRegression(
        **reg_kw,
        solver="lbfgs",
        class_weight="balanced",
        max_iter=2000,
        random_state=random_state,
    )
    # Note: scikit-learn >= 1.5 uses multinomial automatically for multiclass lbfgs.
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def fit_predict_xgb_dmatrix(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    params: dict,
    n_classes: int,
    random_state: int = 42,
    nthread: int = 1,
) -> tuple[np.ndarray, xgb.Booster, SimpleImputer]:
    """Fit shallow regularized XGBoost via native DMatrix and return probabilities.

    Median imputation is fitted strictly on ``X_train`` and applied to ``X_eval``.
    Using native DMatrix preserves exact-tree arithmetic parity while avoiding
    repeated scikit-learn wrapper overhead during permutation loops.
    """
    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(X_train)
    X_ev = imputer.transform(X_eval)

    sample_weights = compute_normalized_balanced_weights(y_train)
    dtrain = xgb.DMatrix(X_tr, label=y_train, weight=sample_weights)
    deval = xgb.DMatrix(X_ev)

    xgb_params = {
        "tree_method": "exact",
        "max_depth": int(params["max_depth"]),
        "min_child_weight": float(params["min_child_weight"]),
        "lambda": float(params["reg_lambda"]),
        "alpha": float(params.get("reg_alpha", 0.5)),
        "eta": float(params["learning_rate"]),
        "subsample": float(params.get("subsample", 0.8)),
        "colsample_bytree": float(params.get("colsample_bytree", 0.6)),
        "seed": int(random_state),
        "nthread": int(nthread),
        "verbosity": 0,
    }
    if n_classes == 2:
        xgb_params["objective"] = "binary:logistic"
        xgb_params["eval_metric"] = "logloss"
    else:
        xgb_params["objective"] = "multi:softprob"
        xgb_params["eval_metric"] = "mlogloss"
        xgb_params["num_class"] = int(n_classes)

    booster = xgb.train(
        params=xgb_params,
        dtrain=dtrain,
        num_boost_round=int(params["n_estimators"]),
    )
    preds = booster.predict(deval)
    if n_classes == 2:
        probs = np.column_stack([1.0 - preds, preds])
    else:
        probs = preds
    return probs, booster, imputer


def count_booster_splits(booster: xgb.Booster) -> int:
    """Count total non-leaf splits across all trees (diagnostic against zero-split collapse)."""
    df_trees = booster.trees_to_dataframe()
    if df_trees.empty:
        return 0
    return int((df_trees["Feature"] != "Leaf").sum())


def get_logreg_grid(custom_grid: Sequence[float] | None = None) -> list[float]:
    return [float(c) for c in (custom_grid if custom_grid is not None else LOGREG_C_GRID)]

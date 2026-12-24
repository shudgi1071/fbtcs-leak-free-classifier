"""FBTCS leak-free nested cross-validation classification package.

Contains two analysis suites prepared for manuscript review:
1. Primary 2026-12-23 suite: Tier 1 penalized logistic regression (main text)
   and Tier 2 shallow regularized XGBoost with gated TreeSHAP (Supplement),
   evaluated under 20 repeats of 5x4 stratified nested CV with whole-pipeline
   label permutations.
2. Retired-baseline audit suite (2026-12-20): Leak-free balanced linear L2
   squared-hinge SVM rerun on all 216 connectivity features with fold-local
   imputation, z-scoring, ANOVA F-statistic screening, (k, C) tuning, and
   Platt calibration inside training folds.
"""

__all__ = [
    "data_io",
    "models",
    "nested_cv",
    "permutation",
    "shap_analysis",
    "svm_leak_free",
]

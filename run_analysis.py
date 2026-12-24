"""CLI entry point for both FBTCS leak-free classifier suites.

Suites available:
    primary (2026-12-23):
        - Tier 1 penalized L2 balanced logistic regression (main text)
        - Tier 2 shallow regularized XGBoost + gated TreeSHAP (Supplement)
        - 20 repeats of 5x4 stratified nested CV (+ optional 10x5 TLE parity check)
        - Whole-pipeline label permutations + Clopper-Pearson 95% CIs + BH-FDR
    svm (2026-12-20):
        - Leak-free balanced linear L2 squared-hinge SVM rerun on Conn-216
        - Inner-fold imputation, z-scoring, ANOVA F-stat screening, (k, C) tuning,
          and Platt calibration strictly inside training folds
        - Whole-pipeline label permutations + Clopper-Pearson 95% CIs + BH-FDR
    all:
        - Runs both suites sequentially and saves a single combined JSON report.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import xgboost

from fbtcs_pipeline.data_io import build_bundle, load_cohort_csv
from fbtcs_pipeline.nested_cv import run_nested_cv_logreg, run_nested_cv_xgb
from fbtcs_pipeline.permutation import benjamini_hochberg, run_label_permutations
from fbtcs_pipeline.shap_analysis import compute_gated_oof_shap
from fbtcs_pipeline.svm_leak_free import DEFAULT_SVM_C_GRID, DEFAULT_SVM_K_GRID, run_nested_cv_svm
from generate_synthetic_demo import make_synthetic_cohort


def _run_primary_suite(args: argparse.Namespace, df) -> dict[str, Any]:
    tier1_records: list[dict[str, Any]] = []
    tier2_records: list[dict[str, Any]] = []
    tier2_shap_cache: list[tuple[list[dict[str, Any]], list[str]]] = []

    for cohort in args.cohorts:
        for target in args.targets:
            for fset in args.feature_sets:
                bundle = build_bundle(df, cohort=cohort, target_name=target, feature_set=fset)

                # Tier 1: Penalized logistic regression (main text)
                res_lr = run_nested_cv_logreg(
                    X=bundle.X,
                    y=bundle.y,
                    n_repeats=args.repeats,
                    outer_splits=args.outer_splits,
                    inner_splits=args.inner_splits,
                    seed=args.seed,
                )
                perm_lr = run_label_permutations(
                    y=bundle.y,
                    observed_auc=res_lr.auc_mean,
                    eval_fn=lambda y_p, p_seed, X=bundle.X: run_nested_cv_logreg(
                        X=X,
                        y=y_p,
                        n_repeats=args.repeats,
                        outer_splits=args.outer_splits,
                        inner_splits=args.inner_splits,
                        seed=p_seed,
                    ).auc_mean,
                    n_permutations=args.permutations,
                    seed=args.seed,
                    escalate_to=args.escalate_to,
                )
                tier1_records.append(
                    {
                        "family": f"tier1_logreg_{target}",
                        "model": "penalized_logreg_l2_balanced",
                        "cohort": cohort,
                        "target": target,
                        "feature_set": fset,
                        "n_samples": int(len(bundle.y)),
                        "n_features": int(bundle.X.shape[1]),
                        "cv_scheme": f"{args.repeats}x {args.outer_splits}x{args.inner_splits}",
                        "auc_mean": res_lr.auc_mean,
                        "auc_sd": res_lr.auc_sd,
                        "brier_mean": res_lr.brier_mean,
                        "brier_skill_score": res_lr.brier_skill_score,
                        "balanced_accuracy": res_lr.balanced_accuracy,
                        "perm_k": perm_lr.k_exceed,
                        "perm_b": perm_lr.n_permutations,
                        "perm_p": perm_lr.p_value,
                        "perm_ci95": [perm_lr.ci95_low, perm_lr.ci95_high],
                        "perm_null_mean": perm_lr.null_mean,
                        "perm_null_sd": perm_lr.null_sd,
                        "escalated_to": perm_lr.escalated_to,
                    }
                )

                # Tier 2: Shallow regularized XGBoost check (Supplement only)
                if not args.skip_xgb and fset in {"Clin-5", "Conn-216", "Combined"}:
                    res_xgb = run_nested_cv_xgb(
                        X=bundle.X,
                        y=bundle.y,
                        n_repeats=args.repeats,
                        outer_splits=args.outer_splits,
                        inner_splits=args.inner_splits,
                        seed=args.seed,
                        capture_shap_models=True,
                        nthread=args.nthread,
                    )
                    perm_xgb = run_label_permutations(
                        y=bundle.y,
                        observed_auc=res_xgb.auc_mean,
                        eval_fn=lambda y_p, p_seed, X=bundle.X: run_nested_cv_xgb(
                            X=X,
                            y=y_p,
                            n_repeats=args.repeats,
                            outer_splits=args.outer_splits,
                            inner_splits=args.inner_splits,
                            seed=p_seed,
                            capture_shap_models=False,
                            nthread=args.nthread,
                        ).auc_mean,
                        n_permutations=args.permutations,
                        seed=args.seed + 777,
                        escalate_to=args.escalate_to,
                    )
                    tier2_records.append(
                        {
                            "family": f"tier2_xgb_{target}",
                            "model": "shallow_xgboost_dmatrix",
                            "cohort": cohort,
                            "target": target,
                            "feature_set": fset,
                            "n_samples": int(len(bundle.y)),
                            "n_features": int(bundle.X.shape[1]),
                            "cv_scheme": f"{args.repeats}x {args.outer_splits}x{args.inner_splits}",
                            "auc_mean": res_xgb.auc_mean,
                            "auc_sd": res_xgb.auc_sd,
                            "brier_mean": res_xgb.brier_mean,
                            "brier_skill_score": res_xgb.brier_skill_score,
                            "balanced_accuracy": res_xgb.balanced_accuracy,
                            "mean_splits_per_fold": res_xgb.mean_splits_per_fold,
                            "perm_k": perm_xgb.k_exceed,
                            "perm_b": perm_xgb.n_permutations,
                            "perm_p": perm_xgb.p_value,
                            "perm_ci95": [perm_xgb.ci95_low, perm_xgb.ci95_high],
                            "perm_null_mean": perm_xgb.null_mean,
                            "perm_null_sd": perm_xgb.null_sd,
                            "escalated_to": perm_xgb.escalated_to,
                        }
                    )
                    tier2_shap_cache.append((res_xgb.oof_shap_items or [], bundle.feature_names))

    # Apply Benjamini-Hochberg FDR within each target family.
    for group in (tier1_records, tier2_records):
        families = sorted({r["family"] for r in group})
        for fam in families:
            idxs = [i for i, r in enumerate(group) if r["family"] == fam]
            qs = benjamini_hochberg([group[i]["perm_p"] for i in idxs])
            for i, q_val in zip(idxs, qs):
                group[i]["fdr_q"] = q_val

    # Compute gated TreeSHAP using the matching family's corrected FDR q-value.
    for rec, (shap_items, fnames) in zip(tier2_records, tier2_shap_cache):
        rec["oof_shap"] = compute_gated_oof_shap(
            shap_items=shap_items,
            feature_names=fnames,
            perm_p_value=rec["perm_p"],
            fdr_q_value=rec["fdr_q"],
            gate_alpha=0.05,
        )

    parity_records: list[dict[str, Any]] = []
    if args.include_10x5_parity:
        for fset in ("Clin-5", "Conn-216", "Combined"):
            if fset not in args.feature_sets:
                continue
            bundle = build_bundle(df, cohort="TLE", target_name="binary", feature_set=fset)
            res_p = run_nested_cv_logreg(
                X=bundle.X,
                y=bundle.y,
                n_repeats=args.repeats,
                outer_splits=10,
                inner_splits=5,
                seed=args.seed,
            )
            parity_records.append(
                {
                    "model": "penalized_logreg_l2_balanced_parity_10x5",
                    "cohort": "TLE",
                    "target": "binary",
                    "feature_set": fset,
                    "cv_scheme": f"{args.repeats}x 10x5",
                    "auc_mean": res_p.auc_mean,
                    "auc_sd": res_p.auc_sd,
                    "balanced_accuracy": res_p.balanced_accuracy,
                }
            )

    return {
        "tier1_logreg": tier1_records,
        "tier2_xgb": tier2_records,
        "parity_10x5_tle_binary": parity_records,
    }


def _run_svm_suite(args: argparse.Namespace, df) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    k_grid = tuple(args.svm_k_grid) if args.svm_k_grid else DEFAULT_SVM_K_GRID
    c_grid = tuple(args.svm_c_grid) if args.svm_c_grid else DEFAULT_SVM_C_GRID

    for cohort in args.cohorts:
        bundle = build_bundle(df, cohort=cohort, target_name="binary", feature_set="Conn-216")
        res_svm = run_nested_cv_svm(
            X=bundle.X,
            y=bundle.y,
            n_repeats=args.svm_repeats,
            outer_splits=args.svm_outer_splits,
            inner_splits=args.svm_inner_splits,
            k_grid=k_grid,
            c_grid=c_grid,
            seed=args.svm_seed,
        )
        perm_svm = run_label_permutations(
            y=bundle.y,
            observed_auc=res_svm.auc_mean,
            eval_fn=lambda y_p, p_seed, X=bundle.X: run_nested_cv_svm(
                X=X,
                y=y_p,
                n_repeats=args.svm_repeats,
                outer_splits=args.svm_outer_splits,
                inner_splits=args.svm_inner_splits,
                k_grid=k_grid,
                c_grid=c_grid,
                seed=p_seed,
            ).auc_mean,
            n_permutations=args.permutations,
            seed=args.svm_seed,
        )
        records.append(
            {
                "model": "leak_free_balanced_linear_svm_squared_hinge",
                "cohort": cohort,
                "target": "binary",
                "feature_set": "Conn-216",
                "n_samples": int(len(bundle.y)),
                "n_features": int(bundle.X.shape[1]),
                "cv_scheme": f"{args.svm_repeats}x {args.svm_outer_splits}x{args.svm_inner_splits}",
                "auc_mean": res_svm.auc_mean,
                "auc_sd": res_svm.auc_sd,
                "balanced_accuracy": res_svm.balanced_accuracy,
                "perm_k": perm_svm.k_exceed,
                "perm_b": perm_svm.n_permutations,
                "perm_p": perm_svm.p_value,
                "perm_ci95": [perm_svm.ci95_low, perm_svm.ci95_high],
                "perm_null_mean": perm_svm.null_mean,
                "perm_null_sd": perm_svm.null_sd,
            }
        )

    qs = benjamini_hochberg([r["perm_p"] for r in records])
    for rec, q_val in zip(records, qs):
        rec["fdr_q"] = q_val

    return {"leak_free_svm_conn216": records}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FBTCS leak-free nested CV classification suites."
    )
    parser.add_argument(
        "--suite",
        choices=("primary", "svm", "all"),
        default="all",
        help="primary (2026-12-23 LogReg+XGB), svm (2026-12-20 leak-free SVM), or all.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true", help="Run on SYNTHETIC demo data only.")
    src.add_argument("--input", help="Path to private institutional cohort CSV (never commit).")

    parser.add_argument("--cohorts", nargs="+", default=["TLE", "LTLE", "RTLE"])
    parser.add_argument("--targets", nargs="+", default=["binary", "recency3"])
    parser.add_argument("--feature-sets", nargs="+", default=["Clin-5", "Conn-216", "Combined"])

    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    parser.add_argument("--include-10x5-parity", action="store_true")
    parser.add_argument("--skip-xgb", action="store_true")

    parser.add_argument("--svm-repeats", type=int, default=20)
    parser.add_argument("--svm-outer-splits", type=int, default=10)
    parser.add_argument("--svm-inner-splits", type=int, default=5)
    parser.add_argument("--svm-k-grid", nargs="+", type=int, default=None)
    parser.add_argument("--svm-c-grid", nargs="+", type=float, default=None)

    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--escalate-to", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--svm-seed", type=int, default=20261220)
    parser.add_argument("--nthread", type=int, default=1)
    parser.add_argument("--output", default="results/fbtcs_results.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.demo:
        df = make_synthetic_cohort(seed=20261224)
        provenance = "SYNTHETIC_DEMO_ONLY_NO_PATIENT_DATA"
    else:
        df = load_cohort_csv(args.input)
        provenance = "EXTERNAL_PRIVATE_INPUT"

    output: dict[str, Any] = {
        "provenance": provenance,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "config": vars(args),
    }

    if args.suite in {"primary", "all"}:
        output["primary_2026_12_23"] = _run_primary_suite(args, df)
    if args.suite in {"svm", "all"}:
        output["svm_audit_2026_12_20"] = _run_svm_suite(args, df)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)
    print(f"Saved results ({provenance}) to {out_path}")


if __name__ == "__main__":
    main()

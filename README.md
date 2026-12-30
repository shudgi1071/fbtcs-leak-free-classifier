# FBTCS Leak-Free Classifier Package

Clean, documented Python code package prepared for co-author review and journal deposit. Contains zero patient data.

## What Is Included

This repository bundles both leak-free classification suites developed for the temporal lobe epilepsy (TLE) focal-to-bilateral tonic-clonic seizure (FBTCS) manuscript revision:

1. **Primary 2026-12-23 suite (`primary`)**
   - **Main text (Tier 1):** L2-penalized balanced logistic regression across `Clin-5` (scan age, sex, education, seizure duration, all-seizure monthly frequency), `Conn-216` (54 subcortical regions by 4 nodal graph metrics: CC, DC, LE, ICC), and `Combined` (`Clin-5` + `Conn-216`). Supports optional Supplement sensitivity sets `Clin-11` and `Combined-11`.
   - **Supplement check (Tier 2):** Shallow regularized XGBoost (`max_depth` in {1, 2}, `min_child_weight = 4.0`, normalized balanced sample weights with mean 1.0, exact tree method via native `DMatrix`), with out-of-fold TreeSHAP rankings computed only when permutation `p < 0.05` and explicitly tagged `EXPLORATORY_FDR_NULL` when Benjamini-Hochberg FDR fails.
   - **Validation scheme:** 20 repeats of 5-fold outer by 4-fold inner stratified nested cross-validation (100 outer test folds total). Five outer folds replace 10-fold CV because 10 folds place roughly 1.5 Remote patients in each RTLE three-group test fold and widen single-pair AUC step size. Includes an optional `--include-10x5-parity` flag for pooled TLE binary comparison against the 10x5 SVM rerun.
   - **Hypothesis testing:** Whole-pipeline label permutations (default `B = 1,000`, optional adaptive tail escalation via `--escalate-to 5000` when the 95% exact Clopper-Pearson CI overlaps `0.05`), Phipson-Smyth exact `(k + 1) / (B + 1)` permutation p-values, and Benjamini-Hochberg FDR correction within each target family.

2. **Leak-free SVM audit suite (`svm`, 2026-12-20)**
   - **Purpose:** Leak-free rerun replacing the retired June 2026 SVM that pre-selected 21 connectivity features using full-cohort SPSS rmMANOVA parameter estimates prior to cross-validation.
   - **Pipeline (strictly inside each training fold):** median imputation, z-score standardization, univariate ANOVA F-statistic top-k screening (`SelectKBest`), `(k, C)` grid tuning, balanced primal L2 squared-hinge SVM (`LinearSVC(loss="squared_hinge", dual=False, class_weight="balanced")`), and Platt calibration (`LogisticRegression` on inner-fold out-of-fold decision scores).
   - **Validation scheme:** Default 20 repeats of 10-fold outer by 5-fold inner stratified nested CV on all 216 connectivity features (`Conn-216`), with whole-pipeline label permutations.

## Key Methodological Safeguards

- **No patient data:** This repository contains no patient-level imaging, clinical, or EMR files. `.gitignore` blocks `*.xlsx`, `*.xls`, `*.sav`, `*.mat`, `data/private/`, and `results/`.
- **Healthy controls excluded:** `build_bundle()` strictly filters to `Cohort_Group == "TLE"`. Including healthy controls as negatives confounds epilepsy diagnosis with FBTCS status, and ICC Deviation is an exact HC-mean subtraction that cancels under fold z-scoring.
- **Outcome proxy blocked:** `Seizure_Frequency_during_FBTCS_per_month` is rejected automatically by `data_io.py` unless explicitly overridden for sensitivity analysis.
- **Zero-split XGBoost defect fixed:** Earlier binary LTLE/RTLE XGBoost runs collapsed to constant stumps (`cvAUC = 0.500`, `SD = 0.000`) because `min_child_weight = 6` exceeded the weighted positive-class Hessian sum. This package uses normalized balanced sample weights (mean = 1.0) and `min_child_weight = 4.0`, and logs `mean_splits_per_fold`.
- **Implementation equivalence note:** The portable `svm_leak_free.py` module uses scikit-learn `LinearSVC(loss="squared_hinge", dual=False, class_weight="balanced")`, solving the same primal L2 squared-hinge objective as the Chapelle (2007) Newton solver used in the December 20, 2026 sandbox audit. Exact floating-point parity against private manuscript tables requires running against the locked institutional cohort files (outside this repository).

## Quick Start (Synthetic Demo Data Only)

```bash
python3 -m pip install -r requirements.txt

# Generate a synthetic cohort matching the expected CSV schema (zero patient data)
python3 generate_synthetic_demo.py

# Fast smoke test across BOTH suites (primary LogReg+XGB and leak-free SVM)
python3 run_analysis.py \
  --suite all \
  --demo \
  --repeats 2 \
  --permutations 5 \
  --svm-repeats 2 \
  --svm-outer-splits 5 \
  --svm-inner-splits 4 \
  --svm-k-grid 5 20 216 \
  --svm-c-grid 0.01 1.0 \
  --output results/demo_smoke_test.json
```

## Full Production Run (On Private Approved Input Outside Git)

```bash
python3 run_analysis.py \
  --suite all \
  --input data/private/fbtcs_cohort_locked.csv \
  --include-10x5-parity \
  --permutations 1000 \
  --escalate-to 5000 \
  --output results/fbtcs_full_results.json
```

## Expected Input CSV Schema

Required columns:
- `Cohort_Group` (`TLE` or `HC`; `HC` rows are automatically dropped)
- `Laterality` (`LTLE` or `RTLE`)
- `FBTCS_Binary` (`0` = FBTCS-, `1` = FBTCS+)
- `Recency_3Group` (`0` = FBTCS-, `1` = Remote, `2` = Recent; required when `recency3` target is selected)
- `Clin-5` columns: `Scan_Age`, `Sex_Male`, `Education_Years`, `Seizure_Duration_Years`, `Seizure_Freq_per_mo` (all-seizure monthly frequency, not the definitional FBTCS-only proxy)
- Connectivity columns prefixed with `CC_`, `DC_`, `LE_`, or `ICC_` (expected 54 regions x 4 metrics = 216 columns)

Optional Supplement `Clin-11` columns: `Age_At_Onset_Years`, `ASM_Count`, `Handedness_NonRight`, `MTS_Status`, `Epilepsy_Side_Right`, `Aura_History`.

## Repository Layout

- `fbtcs_pipeline/data_io.py`: schema validation, HC exclusion, outcome-proxy guard, feature-set builders
- `fbtcs_pipeline/models.py`: Tier 1 penalized logistic regression and Tier 2 shallow regularized XGBoost (`DMatrix`)
- `fbtcs_pipeline/nested_cv.py`: repeated stratified nested CV (`20 x 5 x 4` default, optional `10 x 5` parity check)
- `fbtcs_pipeline/permutation.py`: whole-pipeline label permutations, exact Clopper-Pearson CIs, Benjamini-Hochberg FDR
- `fbtcs_pipeline/shap_analysis.py`: permutation-gated out-of-fold TreeSHAP ranking with FDR status flag
- `fbtcs_pipeline/svm_leak_free.py`: leak-free balanced linear L2 squared-hinge SVM rerun (`10 x 5` default)
- `generate_synthetic_demo.py`: synthetic dataset generator (clearly labeled, zero patient data)
- `run_analysis.py`: unified CLI entry point
- `DATA_AVAILABILITY_AND_APPROVALS.md`: draft *Annals of Neurology* Data Availability statement, co-author approval checklist, and comparison with *Human Brain Mapping* and *Brain Communications*
- `LICENSE`: MIT License template (placeholder copyright holder pending co-author approval)

## Synthetic Data Notice

`synthetic_demo/synthetic_cohort_DEMO_ONLY.csv` contains fabricated random numbers generated solely to verify code execution. It contains no patient data and carries no scientific meaning.

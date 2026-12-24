"""Schema validation, cohort filtering, and feature-set construction.

No patient data are bundled with this package. Real institutional datasets
must remain outside version control and satisfy the governing data-sharing
agreement before use.

Design rules enforced by this module:
- Healthy control (HC) rows are excluded from FBTCS classification because
  including HC as negatives confounds epilepsy diagnosis with FBTCS status,
  and ICC Deviation subtracts the HC mean (which cancels under fold z-scoring).
- The definitional outcome proxy ``Seizure_Frequency_during_FBTCS_per_month``
  is blocked from primary clinical feature sets to prevent target leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

# Primary 5-variable clinical feature set (all-seizure monthly frequency).
CLIN5_COLS: list[str] = [
    "Scan_Age",
    "Sex_Male",
    "Education_Years",
    "Seizure_Duration_Years",
    "Seizure_Freq_per_mo",
]

# Optional 11-variable clinical sensitivity set used only in the Supplement.
# Adjust column names here if your private spreadsheet uses different headers.
CLIN11_EXTRA_COLS: list[str] = [
    "Age_At_Onset_Years",
    "ASM_Count",
    "Handedness_NonRight",
    "MTS_Status",
    "Epilepsy_Side_Right",
    "Aura_History",
]

# Excluded from all primary clinical models (allowed only in dedicated proxy sensitivity).
FORBIDDEN_PROXY_COLS: set[str] = {
    "Seizure_Frequency_during_FBTCS_per_month",
}

CONN_PREFIXES: tuple[str, ...] = ("CC_", "DC_", "LE_", "ICC_")


@dataclass(frozen=True)
class DatasetBundle:
    """Validated matrix and labels for one cohort and target definition."""

    cohort: str
    target_name: str
    feature_set: str
    feature_names: list[str]
    X: np.ndarray
    y: np.ndarray
    class_labels: list[str]
    is_synthetic: bool


def detect_connectivity_columns(df: pd.DataFrame) -> list[str]:
    """Return nodal connectivity columns (expected: 54 regions x 4 metrics = 216)."""
    return [c for c in df.columns if any(c.startswith(p) for p in CONN_PREFIXES)]


def load_cohort_csv(path: str) -> pd.DataFrame:
    """Load a CSV cohort table and check required identifier/label columns."""
    df = pd.read_csv(path)
    required = {"Cohort_Group", "Laterality", "FBTCS_Binary"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    return df


def _guard_no_proxy(cols: Sequence[str], allow_proxy: bool = False) -> None:
    hits = FORBIDDEN_PROXY_COLS.intersection(cols)
    if hits and not allow_proxy:
        raise ValueError(
            f"Refusing to include definitional outcome proxy column(s): {sorted(hits)}. "
            "Remove them from primary models."
        )


def build_bundle(
    df: pd.DataFrame,
    cohort: str,
    target_name: str,
    feature_set: str,
    clin11_cols: Sequence[str] | None = None,
    allow_proxy: bool = False,
) -> DatasetBundle:
    """Filter TLE cohort rows and build (X, y) arrays for nested CV.

    Parameters
    ----------
    df:
        Full input table containing clinical columns, nodal connectivity columns
        (prefixed with CC_, DC_, LE_, or ICC_), ``Cohort_Group`` ('TLE' or 'HC'),
        ``Laterality`` ('LTLE' or 'RTLE'), ``FBTCS_Binary`` (0=FBTCS-, 1=FBTCS+),
        and optionally ``Recency_3Group`` (0=FBTCS-, 1=Remote, 2=Recent).
    cohort:
        One of 'TLE', 'LTLE', 'RTLE'.
    target_name:
        One of 'binary' (FBTCS- vs FBTCS+) or 'recency3' (FBTCS- vs Remote vs Recent).
    feature_set:
        One of 'Clin-5', 'Clin-11', 'Conn-216', 'Combined', 'Combined-11'.
    """
    if cohort not in {"TLE", "LTLE", "RTLE"}:
        raise ValueError(f"Unsupported cohort: {cohort!r}")
    if target_name not in {"binary", "recency3"}:
        raise ValueError(f"Unsupported target_name: {target_name!r}")

    # Strictly exclude healthy controls from FBTCS classification.
    sub = df.loc[df["Cohort_Group"].astype(str).str.upper() == "TLE"].copy()
    if cohort in {"LTLE", "RTLE"}:
        sub = sub.loc[sub["Laterality"].astype(str).str.upper() == cohort].copy()

    if target_name == "binary":
        sub = sub.dropna(subset=["FBTCS_Binary"]).copy()
        y = sub["FBTCS_Binary"].astype(int).to_numpy()
        class_labels = ["FBTCS-", "FBTCS+"]
    else:
        if "Recency_3Group" not in sub.columns:
            raise ValueError("Column 'Recency_3Group' is required for target_name='recency3'.")
        sub = sub.dropna(subset=["Recency_3Group"]).copy()
        y = sub["Recency_3Group"].astype(int).to_numpy()
        class_labels = ["FBTCS-", "Remote", "Recent"]

    conn_cols = detect_connectivity_columns(sub)
    if not conn_cols and feature_set in {"Conn-216", "Combined", "Combined-11"}:
        raise ValueError("No connectivity columns (CC_, DC_, LE_, ICC_) found in input table.")

    if clin11_cols is None:
        clin11_cols = [c for c in CLIN5_COLS + CLIN11_EXTRA_COLS if c in sub.columns]

    feature_map = {
        "Clin-5": list(CLIN5_COLS),
        "Clin-11": list(clin11_cols),
        "Conn-216": list(conn_cols),
        "Combined": list(CLIN5_COLS) + list(conn_cols),
        "Combined-11": list(clin11_cols) + list(conn_cols),
    }
    if feature_set not in feature_map:
        raise ValueError(f"Unsupported feature_set: {feature_set!r}")

    cols = feature_map[feature_set]
    missing_cols = [c for c in cols if c not in sub.columns]
    if missing_cols:
        raise ValueError(f"Missing feature columns for {feature_set}: {missing_cols}")

    _guard_no_proxy(cols, allow_proxy=allow_proxy)

    X = sub[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    is_synth = False
    if "DATA_PROVENANCE" in sub.columns:
        is_synth = bool(sub["DATA_PROVENANCE"].astype(str).str.contains("SYNTHETIC", case=False).all())

    return DatasetBundle(
        cohort=cohort,
        target_name=target_name,
        feature_set=feature_set,
        feature_names=cols,
        X=X,
        y=y,
        class_labels=class_labels,
        is_synthetic=is_synth,
    )

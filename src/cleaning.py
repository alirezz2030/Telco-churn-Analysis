"""
Cleaning module for Telco Customer Churn analysis.

This module contains functions to:
- Load and inspect the raw data
- Standardize categorical values to canonical labels (without breaking acronyms)
- Fix data types (especially TotalCharges stored as text with spaces)
- Repair billing inconsistencies using cross-field checks
- Remove duplicate rows and duplicate customer IDs
- Fill missing values with transparent, non-biasing rules
- Validate the cleaned dataset with hard assertions

Usage:
    from src.cleaning import load_data, clean_data
    df = load_data("data/raw/telco_customer_churn.csv")
    df_clean, log = clean_data(df)
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


# Canonical labels for every categorical column.
# Lower-case + stripped variants are mapped back to these exact labels, so
# acronyms such as "DSL" and labels such as "Month-to-month" are preserved.
CATEGORY_LEVELS: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year", "Unknown"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
    "Churn": ["No", "Yes"],
}

# Plausible bounds for MonthlyCharges (the cheapest real plan is $18 phone-only;
# the most expensive bundle is around $120). Values outside are treated as
# data-entry errors and repaired from billing data where possible.
MONTHLY_CHARGES_MIN = 10.0
MONTHLY_CHARGES_MAX = 200.0
MAX_TENURE_MONTHS = 120


def load_data(filepath: str | Path) -> pd.DataFrame:
    """
    Load the raw Telco churn CSV.

    Parameters
    ----------
    filepath : str or Path
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe exactly as stored in the file.
    """
    # Keep TotalCharges as text: the raw file stores it with spaces and blanks,
    # and clean_total_charges() is responsible for parsing it.
    df = pd.read_csv(filepath, dtype={"TotalCharges": "string"})
    return df


def inspect_data(df: pd.DataFrame) -> dict:
    """
    Produce a quick data-quality summary.

    Returns a dictionary with:
    - shape
    - dtypes
    - missing values per column
    - duplicate row count and duplicate customerID count
    - unique counts for key categorical columns
    """
    summary = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "duplicate_ids": int(df["customerID"].duplicated().sum()) if "customerID" in df.columns else 0,
        "unique_counts": {
            col: int(df[col].nunique())
            for col in [
                "gender", "SeniorCitizen", "Partner", "Dependents",
                "PhoneService", "MultipleLines", "InternetService",
                "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies",
                "Contract", "PaperlessBilling", "PaymentMethod", "Churn",
            ]
            if col in df.columns
        },
    }
    return summary


def standardize_categoricals(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """
    Map messy categorical values to canonical labels.

    Matching is done on a stripped, case-folded copy of each value and then
    mapped back to the canonical spelling defined in ``CATEGORY_LEVELS``.
    This preserves acronyms ("DSL") and hyphenation ("Month-to-month") that a
    blanket ``.str.title()`` would destroy. Missing values stay missing.
    Only values that actually changed are counted in the log.
    """
    df = df.copy()

    for col, levels in CATEGORY_LEVELS.items():
        if col not in df.columns:
            continue

        original = df[col].astype("string").str.strip()
        lookup = {level.casefold(): level for level in levels}
        canonical = original.str.casefold().map(lookup)

        unknown = original.notna() & canonical.isna()
        if unknown.any():
            bad_values = sorted(original[unknown].dropna().unique().tolist())
            raise ValueError(f"Unexpected values in '{col}': {bad_values}")

        changed = original.notna() & (original != canonical)
        if changed.any():
            pairs = (
                pd.DataFrame({"from": original[changed], "to": canonical[changed]})
                .value_counts()
                .reset_index(name="count")
            )
            detail = "; ".join(
                f"'{row['from']}' -> '{row['to']}' ({row['count']})"
                for _, row in pairs.iterrows()
            )
            log.append(f"Normalized {int(changed.sum())} values in '{col}': {detail}")

        # Keep missing values as NaN rather than the string "nan".
        df[col] = canonical.astype(object).where(original.notna(), other=np.nan)

    return df


def clean_total_charges(df: pd.DataFrame, log: list | None = None) -> pd.DataFrame:
    """
    Convert TotalCharges from text (with spaces and empty cells) to numeric.

    Steps:
    1. Strip leading/trailing whitespace.
    2. Replace empty strings with NaN.
    3. Convert to numeric (float); non-empty non-numeric values raise an error.
    """
    df = df.copy()
    if "TotalCharges" not in df.columns:
        return df

    raw = df["TotalCharges"].astype("string")
    stripped = raw.str.strip()
    had_spaces = int((raw.notna() & (raw != stripped)).sum())
    missing_mask = stripped.isna() | (stripped == "")
    blanks = int(missing_mask.sum())
    numeric = pd.to_numeric(stripped.mask(missing_mask, pd.NA), errors="coerce")

    bad = ~missing_mask & numeric.isna()
    if bad.any():
        raise ValueError(f"Non-numeric TotalCharges values: {raw[bad].unique().tolist()}")

    df["TotalCharges"] = numeric.astype(float)

    if log is not None:
        log.append(
            f"Parsed TotalCharges as numeric: stripped whitespace from {had_spaces} values, "
            f"treated {blanks} empty fields as missing"
        )
    return df


def fix_tenure(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """
    Repair negative tenure values using billing data instead of abs().

    A negative tenure is impossible. Instead of blindly flipping the sign, we
    estimate tenure as round(TotalCharges / MonthlyCharges) - an independent
    estimate from the billing columns - and only accept it when it is a
    plausible tenure (between 0 and MAX_TENURE_MONTHS). Rows that cannot be
    repaired this way are dropped and logged.
    """
    df = df.copy()
    if "tenure" not in df.columns:
        return df

    negative = df["tenure"] < 0
    n_neg = int(negative.sum())
    if not n_neg:
        return df

    monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    implied = (total / monthly).round()

    repaired = []
    unresolvable = []
    for idx in df.index[negative]:
        est = implied.at[idx]
        if pd.notna(est) and 0 <= est <= MAX_TENURE_MONTHS:
            repaired.append(f"{df.at[idx, 'customerID']} {int(df.at[idx, 'tenure'])} -> {int(est)}")
            df.at[idx, "tenure"] = int(est)
        else:
            unresolvable.append(df.at[idx, "customerID"])

    if unresolvable:
        df = df.drop(index=df.index[df["customerID"].isin(unresolvable)])
        log.append(
            f"Dropped {len(unresolvable)} rows with negative tenure and no usable billing data: "
            f"{unresolvable}"
        )

    if repaired:
        log.append(
            f"Repaired {len(repaired)} negative tenure values using round(TotalCharges / MonthlyCharges) "
            f"(not abs()): " + "; ".join(repaired)
        )

    return df


def repair_monthly_charges(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """
    Repair implausible MonthlyCharges values using billing consistency.

    Values sentinel-like (e.g. 0.01) or far outside the plausible range
    [MONTHLY_CHARGES_MIN, MONTHLY_CHARGES_MAX] are treated as missing and
    estimated from TotalCharges / tenure where that estimate is itself
    plausible. Otherwise the median for the same InternetService group is used.
    """
    df = df.copy()
    col = "MonthlyCharges"
    if col not in df.columns:
        return df

    invalid = df[col].isna() | (df[col] < MONTHLY_CHARGES_MIN) | (df[col] > MONTHLY_CHARGES_MAX)
    if not invalid.any():
        return df

    group_medians = (
        df.loc[~invalid]
        .groupby("InternetService")[col]
        .median()
        .to_dict()
        if "InternetService" in df.columns
        else {}
    )
    overall_median = float(df.loc[~invalid, col].median())

    repairs = []
    for idx in df.index[invalid]:
        old = df.at[idx, col]
        tenure = df.at[idx, "tenure"]
        total = pd.to_numeric(pd.Series([df.at[idx, "TotalCharges"]]), errors="coerce").iloc[0]

        new_value = np.nan
        source = ""
        if pd.notna(total) and tenure > 0:
            implied = total / tenure
            if MONTHLY_CHARGES_MIN <= implied <= MONTHLY_CHARGES_MAX:
                new_value = round(float(implied), 2)
                source = "TotalCharges / tenure"

        if pd.isna(new_value):
            internet = df.at[idx, "InternetService"] if "InternetService" in df.columns else None
            new_value = round(float(group_medians.get(internet, overall_median)), 2)
            source = f"median for InternetService='{internet}'"

        df.at[idx, col] = new_value
        old_txt = "missing" if pd.isna(old) else f"{old:g}"
        repairs.append(f"{df.at[idx, 'customerID']} {old_txt} -> {new_value:.2f} ({source})")

    log.append(
        f"Repaired {len(repairs)} implausible MonthlyCharges values using billing consistency "
        f"(not IQR capping): " + "; ".join(repairs)
    )
    return df


def remove_duplicates(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """
    Remove exact duplicate rows, then drop any remaining duplicate customerIDs
    (keeping the first occurrence) so every customer appears once.
    """
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates()
    removed_rows = before - len(df)

    removed_ids = 0
    if "customerID" in df.columns:
        dup_ids = df["customerID"].duplicated(keep="first")
        removed_ids = int(dup_ids.sum())
        if removed_ids:
            df = df.loc[~dup_ids]

    if removed_rows or removed_ids:
        log.append(
            f"Removed {removed_rows} exact duplicate rows and {removed_ids} additional rows with "
            "duplicated customerID (kept first occurrence)"
        )
    if "customerID" in df.columns:
        assert not df["customerID"].duplicated().any(), "Duplicate customerID values remain"
    return df.reset_index(drop=True)


def handle_missing_values(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """
    Fill missing values with explicit, documented rules:

    - Contract: fill with "Unknown" (kept as its own category; never imputed
      with the mode, because Contract is a headline variable).
    - OnlineSecurity / TechSupport: if the customer has no internet service,
      fill with "No internet service"; otherwise fill with the mode among
      internet subscribers.
    - TotalCharges: fill with tenure * MonthlyCharges (billing-implied total).
    """
    df = df.copy()

    # 1. Contract: missing is its own category, not the mode.
    if "Contract" in df.columns and df["Contract"].isnull().any():
        n_missing = int(df["Contract"].isnull().sum())
        df["Contract"] = df["Contract"].fillna("Unknown")
        log.append(
            f"Filled {n_missing} missing 'Contract' values with 'Unknown' "
            "(separate category, not mode-imputed)"
        )

    # 2. Service columns: conditional on InternetService.
    if "InternetService" in df.columns:
        for col in ["OnlineSecurity", "TechSupport"]:
            if col not in df.columns or not df[col].isnull().any():
                continue
            missing = df[col].isnull()
            no_internet = missing & (df["InternetService"] == "No")
            has_internet = missing & (df["InternetService"] != "No")
            n_no_internet = int(no_internet.sum())
            n_with_internet = int(has_internet.sum())

            df.loc[no_internet, col] = "No internet service"
            if n_with_internet:
                internet_mode = df.loc[
                    (df["InternetService"] != "No") & df[col].notna(), col
                ].mode()[0]
                df.loc[has_internet, col] = internet_mode
                log.append(
                    f"Filled {int(missing.sum())} missing '{col}': {n_no_internet} with "
                    f"'No internet service' (InternetService='No'), {n_with_internet} with "
                    f"'{internet_mode}' (mode among internet subscribers)"
                )
            else:
                log.append(
                    f"Filled {n_no_internet} missing '{col}' with 'No internet service' "
                    "(InternetService='No')"
                )

    # 3. TotalCharges: use tenure * MonthlyCharges.
    if "TotalCharges" in df.columns and df["TotalCharges"].isnull().any():
        missing = df["TotalCharges"].isnull()
        n_missing = int(missing.sum())
        computed = (df.loc[missing, "tenure"] * df.loc[missing, "MonthlyCharges"]).round(2)
        df.loc[missing, "TotalCharges"] = computed
        log.append(
            f"Filled {n_missing} missing 'TotalCharges' values as tenure * MonthlyCharges "
            f"(range {computed.min():.2f} to {computed.max():.2f})"
        )

    return df


def fix_data_types(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """
    Fix data types:
    - SeniorCitizen, tenure: int
    - MonthlyCharges, TotalCharges: float
    - Churn: map Yes/No to Churn_binary 1/0 for modeling
    """
    df = df.copy()

    int_cols = ["SeniorCitizen", "tenure"]
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)

    float_cols = ["MonthlyCharges", "TotalCharges"]
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)

    if "Churn" in df.columns:
        churn_binary = df["Churn"].map({"Yes": 1, "No": 0})
        assert churn_binary.notna().all(), "Churn contains values other than Yes/No"
        df["Churn_binary"] = churn_binary.astype(int)
        log.append("Created 'Churn_binary' column (Yes=1, No=0) for modeling")

    return df


def validate_clean_data(df: pd.DataFrame) -> None:
    """
    Hard validation of the cleaned dataset. Raises AssertionError on failure.
    """
    # No missing values anywhere
    assert int(df.isnull().sum().sum()) == 0, f"Missing values remain: {df.isnull().sum()[df.isnull().sum() > 0].to_dict()}"

    # Unique customer IDs
    assert df["customerID"].notna().all(), "Missing customerID values"
    assert not df["customerID"].duplicated().any(), "Duplicate customerID values remain"

    # Tenure is non-negative and plausible
    assert df["tenure"].notna().all(), "Missing tenure values"
    assert (df["tenure"] >= 0).all(), "Negative tenure values remain"
    assert (df["tenure"] <= MAX_TENURE_MONTHS).all(), "Implausibly large tenure values remain"

    # Charges are within plausible bounds
    assert (df["MonthlyCharges"] >= MONTHLY_CHARGES_MIN).all(), "MonthlyCharges below plausible minimum"
    assert (df["MonthlyCharges"] <= MONTHLY_CHARGES_MAX).all(), "MonthlyCharges above plausible maximum"
    assert (df["TotalCharges"] >= 0).all(), "Negative TotalCharges values"

    # Churn is consistent
    assert set(df["Churn"].unique()) <= {"No", "Yes"}, "Unexpected Churn values"
    assert ((df["Churn"] == "Yes").astype(int) == df["Churn_binary"]).all(), "Churn_binary does not match Churn"

    # Every categorical value is a canonical label
    for col, levels in CATEGORY_LEVELS.items():
        if col in df.columns:
            unexpected = set(df[col].dropna().unique()) - set(levels)
            assert not unexpected, f"Non-canonical values in '{col}': {sorted(unexpected)}"


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
    """
    Run the full cleaning pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe from load_data().

    Returns
    -------
    tuple of (cleaned_df, cleaning_log)
        cleaned_df : cleaned dataframe
        cleaning_log : list of human-readable strings describing each change
    """
    log: list = []

    # 1. Inspect (record initial state)
    summary = inspect_data(df)
    log.append(f"Loaded raw data: {summary['shape'][0]} rows, {summary['shape'][1]} columns")
    log.append(f"Initial missing values: {sum(summary['missing'].values())} cells")
    log.append(
        f"Initial duplicates: {summary['duplicates']} exact duplicate rows, "
        f"{summary['duplicate_ids']} duplicated customerIDs"
    )

    # 2. Canonicalize categories first (before missing-value fills)
    df = standardize_categoricals(df, log)

    # 3. Parse TotalCharges (text -> numeric)
    df = clean_total_charges(df, log)

    # 4. Repair negative tenure using billing consistency
    df = fix_tenure(df, log)

    # 5. Repair implausible MonthlyCharges using billing consistency
    df = repair_monthly_charges(df, log)

    # 6. Remove duplicates (by row and by customerID)
    df = remove_duplicates(df, log)

    # 7. Fill remaining missing values with documented rules
    df = handle_missing_values(df, log)

    # 8. Fix data types
    df = fix_data_types(df, log)

    # 9. Validate with hard assertions
    validate_clean_data(df)
    log.append("Validation passed: no missing values, unique customerIDs, tenure >= 0, "
               "charges within plausible bounds, canonical categories")

    log.append(f"Final cleaned dataset: {len(df)} rows, {len(df.columns)} columns")
    log.append(f"Remaining missing values: {int(df.isnull().sum().sum())}")

    return df, log


def save_clean_data(df: pd.DataFrame, filepath: str | Path) -> None:
    """
    Save cleaned dataframe to CSV.
    """
    df.to_csv(filepath, index=False)


def save_cleaning_log(log: list, filepath: str | Path) -> None:
    """
    Save the cleaning log as a text file.
    """
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("Data Cleaning Log\n")
        f.write("=" * 60 + "\n\n")
        for i, entry in enumerate(log, 1):
            f.write(f"{i}. {entry}\n")

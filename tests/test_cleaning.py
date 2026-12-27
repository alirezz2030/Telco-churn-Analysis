"""Tests for src/cleaning.py (one or more per cleaning rule)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cleaning import (
    clean_data,
    clean_total_charges,
    fix_data_types,
    fix_tenure,
    handle_missing_values,
    load_data,
    remove_duplicates,
    repair_monthly_charges,
    standardize_categoricals,
    validate_clean_data,
)

ROOT = Path(__file__).resolve().parents[1]
REAL_RAW_PATH = ROOT / "data" / "raw" / "telco_customer_churn.csv"
SYNTHETIC_RAW_PATH = ROOT / "data" / "raw" / "telco_customer_churn_synthetic.csv"


def _raw_row(**overrides):
    """Return one complete raw-schema row (all values valid unless overridden)."""
    row = {
        "customerID": "1000-000",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 10,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "No",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 50.0,
        "TotalCharges": "500.0",
        "Churn": "No",
    }
    row.update(overrides)
    return row


# --- Rule: canonicalize categorical labels (no title-casing, log real changes only) ---

def test_standardize_categoricals_keeps_acronyms_and_counts_only_changes():
    df = pd.DataFrame({
        "Contract": ["Month-to-month", "month-to-month", "One year", "Two year", None],
        "InternetService": ["DSL", "dsl", "Fiber optic", "FIBER OPTIC", None],
        "PaymentMethod": [
            "Electronic check", "ELECTRONIC CHECK", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)",
        ],
    })
    log: list[str] = []

    out = standardize_categoricals(df, log)

    # Canonical labels preserved; acronym/hyphenation not broken by .str.title()
    assert out["Contract"].tolist()[:4] == ["Month-to-month", "Month-to-month", "One year", "Two year"]
    assert pd.isna(out["Contract"].iloc[4])
    assert "Month-To-Month" not in set(out["Contract"].dropna())
    assert out["InternetService"].tolist()[:4] == ["DSL", "DSL", "Fiber optic", "Fiber optic"]
    assert "Dsl" not in set(out["InternetService"].dropna())
    assert out["PaymentMethod"].iloc[1] == "Electronic check"

    # Only the values that actually changed are counted (1 per column, not 5)
    contract_log = [e for e in log if "'Contract'" in e]
    internet_log = [e for e in log if "'InternetService'" in e]
    payment_log = [e for e in log if "'PaymentMethod'" in e]
    assert contract_log == ["Normalized 1 values in 'Contract': 'month-to-month' -> 'Month-to-month' (1)"]
    assert internet_log == [
        "Normalized 2 values in 'InternetService': 'dsl' -> 'DSL' (1); 'FIBER OPTIC' -> 'Fiber optic' (1)"
    ]
    assert payment_log == [
        "Normalized 1 values in 'PaymentMethod': 'ELECTRONIC CHECK' -> 'Electronic check' (1)"
    ]


def test_standardize_categoricals_is_silent_when_values_are_already_canonical():
    df = pd.DataFrame({
        "Contract": ["Month-to-month", "One year", "Two year"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "PaymentMethod": [
            "Electronic check", "Bank transfer (automatic)", "Credit card (automatic)",
        ],
    })
    log: list[str] = []
    out = standardize_categoricals(df, log)
    assert out.to_dict(orient="list") == df.to_dict(orient="list")
    assert log == []


def test_standardize_categoricals_rejects_unknown_categories():
    df = pd.DataFrame({"Contract": ["Month-to-month", "Weekly", None]})
    with pytest.raises(ValueError, match="Unexpected values in 'Contract'"):
        standardize_categoricals(df, [])


# --- Rule: parse TotalCharges text (strip spaces, blanks -> missing, bad text raises) ---

def test_clean_total_charges_strips_spaces_and_marks_blanks_missing():
    df = pd.DataFrame({"TotalCharges": [" 12.5 ", "", None, "3.0", "  " ]})
    log: list[str] = []

    out = clean_total_charges(df, log)

    assert out["TotalCharges"].dtype == float
    assert out["TotalCharges"].iloc[0] == pytest.approx(12.5)
    assert pd.isna(out["TotalCharges"].iloc[1])
    assert pd.isna(out["TotalCharges"].iloc[2])
    assert out["TotalCharges"].iloc[3] == pytest.approx(3.0)
    assert pd.isna(out["TotalCharges"].iloc[4])
    assert log == [
        "Parsed TotalCharges as numeric: stripped whitespace from 2 values, "
        "treated 3 empty fields as missing"
    ]


def test_clean_total_charges_rejects_non_numeric_text():
    df = pd.DataFrame({"TotalCharges": ["12.5", "not-a-number"]})
    with pytest.raises(ValueError, match="Non-numeric TotalCharges"):
        clean_total_charges(df, [])


# --- Rule: repair negative tenure from billing data, drop if unresolvable ---

def test_fix_tenure_repairs_from_billing_ratio_and_drops_unresolvable():
    df = pd.DataFrame([
        {"customerID": "A", "tenure": -5, "MonthlyCharges": 50.0, "TotalCharges": 250.0},   # 250/50 = 5
        {"customerID": "B", "tenure": -5, "MonthlyCharges": 60.0, "TotalCharges": 360.0},   # 360/60 = 6
        {"customerID": "C", "tenure": -5, "MonthlyCharges": 0.0, "TotalCharges": 300.0},    # ratio invalid -> drop
        {"customerID": "D", "tenure": 10, "MonthlyCharges": 50.0, "TotalCharges": 500.0},   # untouched
    ])
    log: list[str] = []

    out = fix_tenure(df, log)

    out = out.set_index("customerID")
    assert out.loc["A", "tenure"] == 5
    assert out.loc["B", "tenure"] == 6
    assert "C" not in out.index
    assert out.loc["D", "tenure"] == 10
    joined = " | ".join(log)
    assert "Repaired 2 negative tenure values" in joined
    assert "not abs()" in joined
    assert "A -5 -> 5" in joined and "B -5 -> 6" in joined
    assert "Dropped 1 rows with negative tenure and no usable billing data" in joined


def test_fix_tenure_is_noop_without_negative_values():
    df = pd.DataFrame([{"customerID": "A", "tenure": 5, "MonthlyCharges": 50.0, "TotalCharges": 250.0}])
    log: list[str] = []
    out = fix_tenure(df, log)
    pd.testing.assert_frame_equal(out, df)
    assert log == []


# --- Rule: repair implausible MonthlyCharges from billing ratio or group median ---

def test_repair_monthly_charges_uses_billing_ratio_then_group_median():
    df = pd.DataFrame([
        # Invalid sentinel, tenure > 0 -> TotalCharges / tenure = 180 / 9 = 20.0
        {"customerID": "A", "InternetService": "DSL", "tenure": 9, "MonthlyCharges": 0.01, "TotalCharges": 180.0},
        # Valid DSL rows establish the group median (50 and 60 -> 55)
        {"customerID": "B", "InternetService": "DSL", "tenure": 10, "MonthlyCharges": 50.0, "TotalCharges": 500.0},
        {"customerID": "C", "InternetService": "DSL", "tenure": 10, "MonthlyCharges": 60.0, "TotalCharges": 600.0},
        # Invalid sentinel, no usable billing ratio -> DSL group median 55.0
        {"customerID": "D", "InternetService": "DSL", "tenure": 0, "MonthlyCharges": 999.99, "TotalCharges": 0.0},
        # Valid row untouched
        {"customerID": "E", "InternetService": "Fiber optic", "tenure": 5, "MonthlyCharges": 80.0, "TotalCharges": 400.0},
    ])
    log: list[str] = []

    out = repair_monthly_charges(df, log).set_index("customerID")

    assert out.loc["A", "MonthlyCharges"] == pytest.approx(20.0)
    assert out.loc["D", "MonthlyCharges"] == pytest.approx(55.0)
    assert out.loc["E", "MonthlyCharges"] == pytest.approx(80.0)
    joined = " | ".join(log)
    assert "Repaired 2 implausible MonthlyCharges values" in joined
    assert "not IQR capping" in joined
    assert "A 0.01 -> 20.00 (TotalCharges / tenure)" in joined
    assert "D 999.99 -> 55.00 (median for InternetService='DSL')" in joined


def test_repair_monthly_charges_is_noop_without_invalid_values():
    df = pd.DataFrame([{"customerID": "A", "InternetService": "DSL", "tenure": 5,
                        "MonthlyCharges": 50.0, "TotalCharges": 250.0}])
    log: list[str] = []
    out = repair_monthly_charges(df, log)
    pd.testing.assert_frame_equal(out, df)
    assert log == []


# --- Rule: remove exact duplicate rows then duplicate customerIDs (keep first) ---

def test_remove_duplicates_drops_exact_rows_then_duplicate_customer_ids():
    df = pd.DataFrame([
        {"customerID": "A", "tenure": 10},
        {"customerID": "A", "tenure": 10},  # exact duplicate row
        {"customerID": "A", "tenure": 20},  # same ID, different data -> second occurrence dropped
        {"customerID": "B", "tenure": 5},
    ])
    log: list[str] = []

    out = remove_duplicates(df, log)

    assert out["customerID"].tolist() == ["A", "B"]
    assert out["tenure"].tolist() == [10, 5]
    assert log == [
        "Removed 1 exact duplicate rows and 1 additional rows with duplicated customerID "
        "(kept first occurrence)"
    ]


def test_remove_duplicates_is_silent_when_nothing_duplicates():
    df = pd.DataFrame([{"customerID": "A", "tenure": 10}, {"customerID": "B", "tenure": 5}])
    log: list[str] = []
    out = remove_duplicates(df, log)
    pd.testing.assert_frame_equal(out, df)
    assert log == []


# --- Rule: fill missing values (Contract -> Unknown, services conditional, TotalCharges = tenure * monthly) ---

def test_handle_missing_values_fills_each_field_by_its_documented_rule():
    df = pd.DataFrame([
        # No internet: missing service fields -> "No internet service"
        {"customerID": "A", "Contract": None, "InternetService": "No",
         "OnlineSecurity": None, "TechSupport": None,
         "tenure": 10, "MonthlyCharges": 20.0, "TotalCharges": np.nan},
        # Internet subscriber: missing services -> mode among subscribers ("No")
        {"customerID": "B", "Contract": "Month-to-month", "InternetService": "DSL",
         "OnlineSecurity": None, "TechSupport": "No",
         "tenure": 4, "MonthlyCharges": 50.0, "TotalCharges": np.nan},
        # Establishes the mode "No" among internet subscribers for TechSupport
        {"customerID": "C", "Contract": "Month-to-month", "InternetService": "DSL",
         "OnlineSecurity": "No", "TechSupport": "No",
         "tenure": 5, "MonthlyCharges": 60.0, "TotalCharges": 300.0},
    ])
    log: list[str] = []

    out = handle_missing_values(df, log).set_index("customerID")

    assert out.loc["A", "Contract"] == "Unknown"
    assert out.loc["B", "Contract"] == "Month-to-month"
    assert out.loc["A", "OnlineSecurity"] == "No internet service"
    assert out.loc["A", "TechSupport"] == "No internet service"
    assert out.loc["B", "OnlineSecurity"] == "No"
    assert out.loc["B", "TechSupport"] == "No"
    assert out.loc["A", "TotalCharges"] == pytest.approx(10 * 20.0)
    assert out.loc["B", "TotalCharges"] == pytest.approx(4 * 50.0)
    assert out.loc["C", "TotalCharges"] == pytest.approx(300.0)
    joined = " | ".join(log)
    assert "Filled 1 missing 'Contract' values with 'Unknown'" in joined
    assert (
        "Filled 2 missing 'OnlineSecurity': 1 with 'No internet service' "
        "(InternetService='No'), 1 with 'No' (mode among internet subscribers)"
    ) in joined
    assert "Filled 1 missing 'TechSupport' with 'No internet service' (InternetService='No')" in joined
    assert "Filled 2 missing 'TotalCharges' values as tenure * MonthlyCharges" in joined


# --- Rule: fix dtypes and create Churn_binary ---

def test_fix_data_types_casts_columns_and_creates_churn_binary():
    df = pd.DataFrame([
        {"SeniorCitizen": 1, "tenure": 3, "MonthlyCharges": "50.5", "TotalCharges": "151.5", "Churn": "Yes"},
        {"SeniorCitizen": 0, "tenure": 4, "MonthlyCharges": "60.0", "TotalCharges": "240", "Churn": "No"},
    ])
    log: list[str] = []

    out = fix_data_types(df, log)

    assert out["SeniorCitizen"].dtype.kind == "i"
    assert out["tenure"].dtype.kind == "i"
    assert out["MonthlyCharges"].dtype.kind == "f"
    assert out["TotalCharges"].dtype.kind == "f"
    assert out["Churn_binary"].tolist() == [1, 0]
    assert log == ["Created 'Churn_binary' column (Yes=1, No=0) for modeling"]


def test_fix_data_types_rejects_unknown_churn_values():
    df = pd.DataFrame([{"SeniorCitizen": 0, "tenure": 4, "MonthlyCharges": 60.0,
                        "TotalCharges": 240.0, "Churn": "Maybe"}])
    with pytest.raises(AssertionError, match="Churn contains values other than Yes/No"):
        fix_data_types(df, [])


# --- Rule: validation catches invariant violations ---

def test_validate_clean_data_rejects_invalid_frames():
    raw = load_data(SYNTHETIC_RAW_PATH)
    clean, _ = clean_data(raw)

    validate_clean_data(clean)  # valid frame passes

    duplicate = pd.concat([clean, clean.iloc[[0]]], ignore_index=True)
    with pytest.raises(AssertionError, match="Duplicate customerID"):
        validate_clean_data(duplicate)

    bad_charge = clean.copy()
    bad_charge.loc[0, "MonthlyCharges"] = 0.01
    with pytest.raises(AssertionError, match="MonthlyCharges below plausible minimum"):
        validate_clean_data(bad_charge)

    bad_tenure = clean.copy()
    bad_tenure.loc[0, "tenure"] = -1
    with pytest.raises(AssertionError, match="Negative tenure"):
        validate_clean_data(bad_tenure)

    bad_churn = clean.copy()
    bad_churn.loc[0, "Churn_binary"] = 1 - bad_churn.loc[0, "Churn_binary"]
    with pytest.raises(AssertionError, match="Churn_binary does not match Churn"):
        validate_clean_data(bad_churn)


# --- Integration: full pipeline on both raw files ---

def test_full_clean_pipeline_with_principled_imputations_and_validation():
    raw = pd.DataFrame([
        # Missing Contract -> Unknown (not mode); no internet -> "No internet service"
        _raw_row(customerID="1000-001", Contract=None, InternetService="No",
                 PhoneService="No", MultipleLines="No phone service",
                 OnlineSecurity=None, TechSupport=None,
                 MonthlyCharges=20.0, TotalCharges=""),
        # Missing service values for an internet user -> mode among internet users ("No")
        _raw_row(customerID="1000-002", Contract="month-to-month",
                 InternetService="Fiber optic", OnlineSecurity=None, TechSupport=None,
                 MonthlyCharges=60.0, TotalCharges=" 600.0 ", Churn="Yes"),
        # Exact duplicate of 1000-002 (should be removed)
        _raw_row(customerID="1000-002", Contract="month-to-month",
                 InternetService="Fiber optic", OnlineSecurity=None, TechSupport=None,
                 MonthlyCharges=60.0, TotalCharges=" 600.0 ", Churn="Yes"),
        # Negative tenure -> repaired from TotalCharges / MonthlyCharges = 250 / 50 = 5
        _raw_row(customerID="1000-004", Contract="One year", tenure=-5,
                 MonthlyCharges=50.0, TotalCharges="250.0"),
        # MonthlyCharges sentinel 0.01 -> repaired from 180 / 9 = 20.0
        _raw_row(customerID="1000-005", Contract="Two year", tenure=9,
                 MonthlyCharges=0.01, TotalCharges="180.0"),
    ])

    clean, log = clean_data(raw)

    assert len(clean) == 4
    assert not clean["customerID"].duplicated().any()
    assert int(clean.isnull().sum().sum()) == 0
    validate_clean_data(clean)  # does not raise

    row1 = clean.set_index("customerID").loc["1000-001"]
    assert row1["Contract"] == "Unknown"
    assert row1["OnlineSecurity"] == "No internet service"
    assert row1["TechSupport"] == "No internet service"
    assert row1["TotalCharges"] == pytest.approx(10 * 20.0)

    row2 = clean.set_index("customerID").loc["1000-002"]
    assert row2["Contract"] == "Month-to-month"  # case normalized, not title-cased
    assert row2["OnlineSecurity"] == "No"        # mode among internet subscribers
    assert row2["TechSupport"] == "No"
    assert row2["TotalCharges"] == pytest.approx(600.0)

    row4 = clean.set_index("customerID").loc["1000-004"]
    assert row4["tenure"] == 5  # round(250 / 50), not abs()

    row5 = clean.set_index("customerID").loc["1000-005"]
    assert row5["MonthlyCharges"] == pytest.approx(20.0)

    joined = " | ".join(log)
    assert "with 'Unknown'" in joined
    assert "tenure * MonthlyCharges" in joined
    assert "not abs()" in joined
    assert "not IQR capping" in joined
    assert "Normalized 2 values in 'Contract'" in joined  # includes the duplicate row


def test_synthetic_messy_dataset_cleans_to_expected_invariants_and_zero_counts():
    """Synthetic messy file is now kept only as a fixture for the cleaning rules."""
    raw = load_data(SYNTHETIC_RAW_PATH)
    assert len(raw) == 1015
    assert raw["TotalCharges"].dtype == "string"  # parsed as text, not auto-numeric

    raw_tc = pd.to_numeric(raw["TotalCharges"].astype("string").str.strip(), errors="coerce")
    after_dedupe = raw.drop_duplicates()
    dedupe_tc = pd.to_numeric(after_dedupe["TotalCharges"].astype("string").str.strip(), errors="coerce")
    # README used to say 73 zeros; raw has 74, and the one duplicated zero row makes 73 after dedupe
    assert int((raw_tc == 0).sum()) == 74
    assert int((dedupe_tc == 0).sum()) == 73
    assert raw["TotalCharges"].isna().sum() == 30  # blanks stored as NaN in this fixture

    clean, log = clean_data(raw)

    assert len(clean) == 1000
    assert int(clean.isnull().sum().sum()) == 0
    assert not clean["customerID"].duplicated().any()
    assert (clean["tenure"] >= 0).all()
    assert clean["MonthlyCharges"].between(10, 200).all()
    assert (clean["TotalCharges"] >= 0).all()
    assert set(clean["InternetService"]) == {"DSL", "Fiber optic", "No"}
    assert set(clean["Contract"]) == {"Month-to-month", "One year", "Two year", "Unknown"}
    assert set(clean["PaymentMethod"]) <= {
        "Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"
    }
    assert "Dsl" not in set(clean["InternetService"])
    assert "Fiber Optic" not in set(clean["InternetService"])
    assert clean["Contract"].value_counts()["Unknown"] == 20
    assert int((clean["TotalCharges"] == 0).sum()) == 73  # zeros survive cleaning as zeros
    # TotalCharges filled via tenure * MonthlyCharges lines up with billing data
    assert clean["TotalCharges"].corr(clean["tenure"] * clean["MonthlyCharges"]) > 0.95

    validate_clean_data(clean)
    joined = " | ".join(log)
    assert "15 exact duplicate rows, 15 duplicated customerIDs" in joined
    assert "18 values in 'Contract'" in joined
    assert "20 values in 'PaymentMethod'" in joined
    assert "Filled 20 missing 'Contract' values with 'Unknown'" in joined
    assert "Filled 30 missing 'TotalCharges' values as tenure * MonthlyCharges" in joined


def test_real_ibm_dataset_cleans_to_expected_invariants():
    """Real IBM Telco Customer Churn: 7,043 customers, 26.5% churn, 11 blank TotalCharges."""
    raw = load_data(REAL_RAW_PATH)
    assert raw.shape == (7043, 21)
    assert raw["TotalCharges"].dtype == "string"
    assert int(raw.duplicated().sum()) == 0
    assert int(raw["customerID"].duplicated().sum()) == 0
    blanks = raw["TotalCharges"].astype("string").str.strip().eq("") | raw["TotalCharges"].isna()
    assert int(blanks.sum()) == 11
    assert int((raw["tenure"] == 0).sum()) == 11
    assert int((raw["Churn"] == "Yes").sum()) == 1869

    clean, log = clean_data(raw)

    assert clean.shape == (7043, 22)
    assert int(clean.isnull().sum().sum()) == 0
    assert not clean["customerID"].duplicated().any()
    assert clean["Churn_binary"].sum() == 1869
    assert clean["Churn_binary"].mean() == pytest.approx(0.26536987, rel=1e-5)
    assert int((clean["TotalCharges"] == 0).sum()) == 11  # 11 blank rows all have tenure 0
    assert clean["Contract"].value_counts().get("Unknown", 0) == 0
    assert clean["MonthlyCharges"].between(18.25, 118.75).all()
    assert clean["tenure"].between(0, 72).all()

    validate_clean_data(clean)
    joined = " | ".join(log)
    assert "Loaded raw data: 7043 rows, 21 columns" in joined
    assert "Parsed TotalCharges as numeric: stripped whitespace from 11 values, treated 11 empty fields as missing" in joined
    assert "Filled 11 missing 'TotalCharges' values as tenure * MonthlyCharges" in joined
    # Rules for injected messiness must not fabricate changes on the clean real file
    assert "Normalized" not in joined
    assert "Repaired" not in joined
    assert "Dropped" not in joined
    assert "Removed" not in joined

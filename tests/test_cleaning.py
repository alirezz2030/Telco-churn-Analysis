"""Tests for src/cleaning.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cleaning import (
    clean_data,
    load_data,
    standardize_categoricals,
    validate_clean_data,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "telco_customer_churn.csv"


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


def test_standardize_categoricals_rejects_unknown_categories():
    df = pd.DataFrame({"Contract": ["Month-to-month", "Weekly", None]})
    with pytest.raises(ValueError, match="Unexpected values in 'Contract'"):
        standardize_categoricals(df, [])


def test_clean_data_uses_principled_imputations_and_validates():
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


def test_real_dataset_cleans_to_expected_invariants():
    raw = load_data(RAW_PATH)
    assert len(raw) == 1015
    assert raw["TotalCharges"].dtype == "string"  # parsed as text, not auto-numeric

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
    # TotalCharges filled via tenure * MonthlyCharges lines up with billing data
    assert clean["TotalCharges"].corr(clean["tenure"] * clean["MonthlyCharges"]) > 0.95

    validate_clean_data(clean)
    joined = " | ".join(log)
    assert "15 exact duplicate rows, 15 duplicated customerIDs" in joined
    assert "18 values in 'Contract'" in joined
    assert "20 values in 'PaymentMethod'" in joined
    assert "Filled 20 missing 'Contract' values with 'Unknown'" in joined
    assert "Filled 30 missing 'TotalCharges' values as tenure * MonthlyCharges" in joined

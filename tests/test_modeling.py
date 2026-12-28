"""Tests for src/modeling.py (design matrix, model fit, CV, holdout)."""
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

from src.cleaning import clean_data, load_data
from src.modeling import (
    BASE_FEATURE_COLS,
    build_design_matrix,
    coefficient_table,
    compute_vif,
    cross_val_auc,
    evaluate_holdout,
    fit_logit,
)

ROOT = Path(__file__).resolve().parents[1]
REAL_RAW_PATH = ROOT / "data" / "raw" / "telco_customer_churn.csv"
SYNTHETIC_RAW_PATH = ROOT / "data" / "raw" / "telco_customer_churn_synthetic.csv"


@pytest.fixture(scope="module")
def real_clean():
    raw = load_data(REAL_RAW_PATH)
    clean, _ = clean_data(raw)
    return clean


@pytest.fixture(scope="module")
def synthetic_clean():
    raw = load_data(SYNTHETIC_RAW_PATH)
    clean, _ = clean_data(raw)
    return clean


def test_design_matrix_real_data_has_21_predictors_and_no_missing_or_constant_columns(real_clean):
    X, y, cols = build_design_matrix(real_clean)

    assert X.shape == (7043, 21)
    assert len(cols) == 21
    assert cols == BASE_FEATURE_COLS
    assert "MonthlyCharges" not in cols  # removed after VIF diagnostic
    assert "TotalCharges" not in cols
    assert "Contract_Unknown" not in cols  # real IBM data has no Unknown contracts
    assert not X.isna().any().any()
    assert (X.nunique() > 1).all(), "every predictor must vary"
    assert len(y) == 7043
    assert set(y.unique()) == {0, 1}
    assert int(y.sum()) == 1869

    # Deterministic dummy coding spot checks
    first = real_clean.iloc[0]
    assert X.iloc[0]["gender_Male"] == (1 if first["gender"] == "Male" else 0)
    assert X.iloc[0]["Contract_Two year"] == (1 if first["Contract"] == "Two year" else 0)
    assert X.iloc[0]["tenure"] == float(first["tenure"])


def test_design_matrix_synthetic_data_includes_unknown_contract_dummy(synthetic_clean):
    X, y, cols = build_design_matrix(synthetic_clean)

    assert X.shape == (1000, 22)
    assert len(cols) == 22
    assert "MonthlyCharges" not in cols
    assert "Contract_Unknown" in cols
    assert cols.index("Contract_Unknown") == cols.index("Contract_Two year") + 1
    assert int(X["Contract_Unknown"].sum()) == 20
    assert int(y.sum()) == 419
    assert not X.isna().any().any()
    assert (X.nunique() > 1).all()


def test_vif_diagnostic_flags_candidate_model_and_final_model_is_clean(real_clean):
    X_candidate, _, candidate_cols = build_design_matrix(
        real_clean, include_monthly_charges=True
    )
    assert X_candidate.shape == (7043, 22)
    assert candidate_cols == [
        "tenure",
        "MonthlyCharges",
        "SeniorCitizen",
        *BASE_FEATURE_COLS[2:],
    ]

    candidate_vif = compute_vif(X_candidate).set_index("feature")["vif"]
    assert candidate_vif["MonthlyCharges"] > 100
    assert candidate_vif["InternetService_Fiber optic"] > 100

    X_final, _, _ = build_design_matrix(real_clean)
    final_vif = compute_vif(X_final)
    assert final_vif["vif"].max() < 5
    assert final_vif.set_index("feature").loc["InternetService_Fiber optic", "vif"] < 5


def test_design_matrix_fails_loudly_on_missing_input_column(real_clean):
    broken = real_clean.drop(columns=["PaymentMethod"])
    with pytest.raises(AssertionError, match="Missing required columns"):
        build_design_matrix(broken)


def test_design_matrix_fails_loudly_on_unexpected_category(real_clean):
    broken = real_clean.copy()
    broken.loc[broken.index[0], "Contract"] = "Weekly"
    with pytest.raises(AssertionError, match="Unexpected Contract values"):
        build_design_matrix(broken)


def test_design_matrix_fails_loudly_on_constant_predictor(real_clean):
    # Restrict to men so gender_Male is all ones -> constant predictor must raise
    subset = real_clean[real_clean["gender"] == "Male"].copy()
    with pytest.raises(AssertionError, match="Constant columns"):
        build_design_matrix(subset)


def test_design_matrix_fails_loudly_without_churn(real_clean):
    broken = real_clean.drop(columns=["Churn", "Churn_binary"])
    with pytest.raises(AssertionError, match="Missing required columns"):
        build_design_matrix(broken)


def test_fitted_model_and_coefficient_table_are_consistent(real_clean):
    X, y, cols = build_design_matrix(real_clean)
    model = fit_logit(X, y)
    table = coefficient_table(model)

    assert model.converged
    assert 0.20 < model.prsquared < 0.40  # real data: ~0.282
    assert len(table) == len(cols) + 1
    assert table["feature"].iloc[0] == "const"
    predictors = table[table["feature"] != "const"]
    assert len(predictors) == 21
    assert "MonthlyCharges" not in set(predictors["feature"])
    assert not predictors["q_value_bh"].isna().any()
    assert np.isnan(table.loc[table["feature"] == "const", "q_value_bh"]).all()
    # BH q-values can never be smaller than raw p-values
    assert (predictors["q_value_bh"] >= predictors["p_value"] - 1e-12).all()
    # Odds ratios are exp(coefficients)
    np.testing.assert_allclose(predictors["odds_ratio"], np.exp(predictors["coefficient"]))
    # Contract and tenure are the dominant real-data signals
    indexed = predictors.set_index("feature")
    assert indexed.loc["tenure", "odds_ratio"] < 1
    assert indexed.loc["Contract_Two year", "odds_ratio"] < 1
    # Once the collinear MonthlyCharges term is dropped, fiber is a clear signal
    assert indexed.loc["InternetService_Fiber optic", "odds_ratio"] > 2
    assert indexed.loc["InternetService_Fiber optic", "p_value"] < 1e-10
    assert indexed.loc["InternetService_Fiber optic", "q_value_bh"] < 1e-10
    assert indexed.loc["InternetService_Fiber optic", "significant_bh_0.05"]


def test_holdout_and_cross_validated_auc_on_real_data(real_clean):
    X, y, _ = build_design_matrix(real_clean)

    holdout = evaluate_holdout(X, y, test_size=0.2, seed=42)
    assert holdout["n_train"] == 5634
    assert holdout["n_test"] == 1409
    assert holdout["tp"] + holdout["fp"] + holdout["tn"] + holdout["fn"] == 1409
    assert holdout["tp"] + holdout["fn"] == 374  # positives in the test split
    assert 0.75 < holdout["test_auc"] < 0.95
    assert 0.75 < holdout["train_auc"] < 0.95
    assert holdout["accuracy_pct"] > holdout["baseline_pct"]
    assert holdout["top_20pct"]["capture_pct"] > 35  # top 20% captures far more than 20% of churners
    assert len(holdout["y_test"]) == 1409
    assert len(holdout["p_test"]) == 1409

    cv = cross_val_auc(X, y, n_splits=5, seed=42)
    assert cv["n_splits"] == 5
    assert len(cv["fold_aucs"]) == 5
    assert all(0.75 < a < 0.95 for a in cv["fold_aucs"])
    assert cv["mean_auc"] == pytest.approx(np.mean(cv["fold_aucs"]))
    assert cv["sd_auc"] == pytest.approx(np.std(cv["fold_aucs"], ddof=1))
    assert cv["sd_auc"] < 0.05  # folds should agree closely
    # Cross-validated AUC is in the same range as the single holdout estimate
    assert abs(cv["mean_auc"] - holdout["test_auc"]) < 0.05


def test_fit_logit_adds_one_intercept_and_predicts_probabilities(real_clean):
    X, y, _ = build_design_matrix(real_clean)
    model = fit_logit(X, y)
    X_const = sm.add_constant(X, has_constant="add")
    probs = model.predict(X_const)
    assert len(probs) == len(y)
    assert (probs > 0).all() and (probs < 1).all()
    assert probs.mean() == pytest.approx(y.mean(), abs=0.01)

"""
Logistic-regression design matrix, fitting and evaluation for Telco churn.

The design matrix is built explicitly (stable, auditable column names) and
validates itself: required inputs must exist, there must be no missing values,
no constant columns, and TotalCharges must stay out because it is collinear
with tenure x MonthlyCharges.

MonthlyCharges is excluded from the final model by default: it is almost a
deterministic function of internet type plus the add-on service flags (the
candidate model that includes it has VIF > 800 for MonthlyCharges and > 140
for Fiber optic). Pass ``include_monthly_charges=True`` only to reproduce that
pre-drop candidate model for the VIF diagnostic.

`Contract_Unknown` is included only when the cleaned data actually contains
contracts with the "Unknown" category (the synthetic messy test file has 20;
the real IBM file has none), so the model never carries an all-zero column.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.analysis import (
    benjamini_hochberg,
    rank_capture,
    roc_auc,
    stratified_folds,
    stratified_holdout_mask,
)

# Raw columns the design-matrix builder needs. MonthlyCharges is retained as a
# required input for the candidate-model VIF diagnostic, but is not part of the
# default (final) predictor set.
NUMERIC_COLS = ["tenure", "MonthlyCharges", "SeniorCitizen"]
YES_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling",
]
CONTRACT_LEVELS = ["One year", "Two year"]
INTERNET_LEVELS = ["Fiber optic", "No"]
PAYMENT_LEVELS = [
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
]
REQUIRED_INPUT_COLS = [
    *NUMERIC_COLS,
    *YES_COLS,
    "gender",
    "Partner",
    "Dependents",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "Churn",
]

# 21 predictors in the final VIF-cleaned model (plus Contract_Unknown if present).
# MonthlyCharges is deliberately absent; add it only via include_monthly_charges
# for the pre-drop diagnostic.
BASE_FEATURE_COLS = [
    "tenure",
    "SeniorCitizen",
    "gender_Male",
    "Partner_Yes",
    "Dependents_Yes",
    "PhoneService_Yes",
    "MultipleLines_Yes",
    "OnlineSecurity_Yes",
    "OnlineBackup_Yes",
    "DeviceProtection_Yes",
    "TechSupport_Yes",
    "StreamingTV_Yes",
    "StreamingMovies_Yes",
    "PaperlessBilling_Yes",
    "Contract_One year",
    "Contract_Two year",
    "InternetService_Fiber optic",
    "InternetService_No",
    "PaymentMethod_Credit card (automatic)",
    "PaymentMethod_Electronic check",
    "PaymentMethod_Mailed check",
]
OPTIONAL_FEATURE_COLS = ["Contract_Unknown"]


def build_design_matrix(
    df: pd.DataFrame, include_monthly_charges: bool = False
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Build the auditable design matrix for the churn logistic regression.

    MonthlyCharges is excluded by default because it is collinear with the
    internet/service flags (VIF > 800 in the 22-predictor candidate model).
    Set ``include_monthly_charges=True`` only to rebuild that candidate model
    for the VIF diagnostic.

    Returns (X, y, feature_cols). Raises AssertionError if an expected input
    or predictor is missing, if the matrix contains missing values or constant
    columns, or if TotalCharges sneaks into the predictors.
    """
    missing_inputs = [c for c in REQUIRED_INPUT_COLS if c not in df.columns]
    assert not missing_inputs, f"Missing required columns: {missing_inputs}"
    if "Churn_binary" in df.columns:
        y = df["Churn_binary"].astype(int)
    else:
        y = df["Churn"].map({"Yes": 1, "No": 0})
    assert y.notna().all(), "Churn contains values other than Yes/No"
    y = y.astype(int)
    assert set(y.unique()) <= {0, 1}, "Churn_binary must be 0/1"

    # Never silently drop unexpected contract values: the builder maps only the
    # levels it knows about, so flag anything else before building dummies.
    contract_values = set(df["Contract"].dropna().unique())
    allowed_contract = set(CONTRACT_LEVELS) | {"Month-to-month", "Unknown"}
    unexpected_contract = contract_values - allowed_contract
    assert not unexpected_contract, f"Unexpected Contract values: {sorted(unexpected_contract)}"
    unexpected_internet = set(df["InternetService"].dropna().unique()) - set(INTERNET_LEVELS) - {"DSL"}
    assert not unexpected_internet, f"Unexpected InternetService values: {sorted(unexpected_internet)}"
    unexpected_payment = set(df["PaymentMethod"].dropna().unique()) - set(PAYMENT_LEVELS) - {"Bank transfer (automatic)"}
    assert not unexpected_payment, f"Unexpected PaymentMethod values: {sorted(unexpected_payment)}"

    model_df = pd.DataFrame(index=df.index)

    model_df["tenure"] = df["tenure"].astype(float)
    if include_monthly_charges:
        model_df["MonthlyCharges"] = df["MonthlyCharges"].astype(float)
    model_df["SeniorCitizen"] = df["SeniorCitizen"].astype(float)

    for col in YES_COLS:
        model_df[f"{col}_Yes"] = (df[col] == "Yes").astype(int)

    model_df["gender_Male"] = (df["gender"] == "Male").astype(int)
    model_df["Partner_Yes"] = (df["Partner"] == "Yes").astype(int)
    model_df["Dependents_Yes"] = (df["Dependents"] == "Yes").astype(int)

    for level in CONTRACT_LEVELS:
        model_df[f"Contract_{level}"] = (df["Contract"] == level).astype(int)

    has_unknown = "Unknown" in contract_values
    if has_unknown:
        model_df["Contract_Unknown"] = (df["Contract"] == "Unknown").astype(int)

    for level in INTERNET_LEVELS:
        model_df[f"InternetService_{level}"] = (df["InternetService"] == level).astype(int)
    for level in PAYMENT_LEVELS:
        model_df[f"PaymentMethod_{level}"] = (df["PaymentMethod"] == level).astype(int)

    feature_cols = list(BASE_FEATURE_COLS)
    if has_unknown:
        # Keep Contract dummies together, right after the other Contract terms.
        insert_at = feature_cols.index("Contract_Two year") + 1
        feature_cols.insert(insert_at, "Contract_Unknown")
    if include_monthly_charges:
        # Preserve the pre-drop candidate-model column order for diagnostics.
        feature_cols.insert(feature_cols.index("tenure") + 1, "MonthlyCharges")

    missing_cols = [c for c in feature_cols if c not in model_df.columns]
    assert not missing_cols, f"Missing model columns: {missing_cols}"
    assert "TotalCharges" not in feature_cols, (
        "TotalCharges should not be in the model (multicollinearity)"
    )
    assert (include_monthly_charges or "MonthlyCharges" not in feature_cols), (
        "MonthlyCharges must be excluded from the default model"
    )
    assert set(feature_cols) == set(model_df.columns), (
        "Model matrix has columns not listed in feature_cols"
    )

    X = model_df[feature_cols].astype(float)
    assert not X.isna().any().any(), "Model matrix contains missing values"
    constant_cols = [c for c in feature_cols if X[c].nunique() < 2]
    assert not constant_cols, f"Constant columns in model matrix: {constant_cols}"

    expected = len(BASE_FEATURE_COLS) + int(has_unknown) + int(include_monthly_charges)
    assert len(feature_cols) == expected, (
        f"Expected {expected} predictors, got {len(feature_cols)}"
    )
    return X, y, feature_cols


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """
    Variance inflation factor for each predictor in X (intercept included).

    Returns a DataFrame with columns ``feature`` and ``vif``, sorted from the
    largest VIF to the smallest. VIF = 1 / (1 - R^2_j), where R^2_j comes from
    regressing predictor j on all the other predictors plus an intercept.
    """
    assert not X.isna().any().any(), "Cannot compute VIF with missing values"
    constant_cols = [c for c in X.columns if X[c].nunique() < 2]
    assert not constant_cols, f"Constant columns in VIF matrix: {constant_cols}"
    X_float = X.astype(float)
    X_const = sm.add_constant(X_float, has_constant="add")
    vifs = [
        float(variance_inflation_factor(X_const.values, i + 1))
        for i in range(X_float.shape[1])
    ]
    return (
        pd.DataFrame({"feature": list(X_float.columns), "vif": vifs})
        .sort_values(["vif", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )


def fit_logit(X: pd.DataFrame, y: pd.Series, maxiter: int = 500):
    """Fit a logistic regression with an intercept added explicitly."""
    X_const = sm.add_constant(X, has_constant="add")
    return sm.Logit(y, X_const).fit(disp=0, maxiter=maxiter)


def coefficient_table(model) -> pd.DataFrame:
    """
    Coefficient table with odds ratios, raw p-values and BH q-values.

    BH is applied within the non-intercept predictor family only.
    """
    table = pd.DataFrame(
        {
            "feature": model.params.index,
            "coefficient": model.params.values,
            "std_error": model.bse.values,
            "z_value": model.tvalues.values,
            "p_value": model.pvalues.values,
            "odds_ratio": np.exp(model.params.values),
        }
    )
    is_predictor = table["feature"] != "const"
    table["q_value_bh"] = np.nan
    table.loc[is_predictor, "q_value_bh"] = benjamini_hochberg(
        table.loc[is_predictor, "p_value"].to_numpy()
    )
    table["significant_raw_0.05"] = table["p_value"] < 0.05
    table["significant_bh_0.05"] = table["q_value_bh"] < 0.05
    return table


def evaluate_holdout(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    seed: int = 42,
    threshold: float = 0.5,
) -> dict:
    """Fit on the training split and evaluate ROC AUC, confusion matrix and capture."""
    test_mask = stratified_holdout_mask(y.to_numpy(), test_size=test_size, seed=seed)
    train_mask = ~test_mask

    train_model = fit_logit(X.loc[train_mask], y.loc[train_mask])
    X_train = sm.add_constant(X.loc[train_mask], has_constant="add")
    X_test = sm.add_constant(X.loc[test_mask], has_constant="add")

    p_train = train_model.predict(X_train)
    p_test = train_model.predict(X_test)
    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    train_auc = roc_auc(y_train.to_numpy(), p_train.to_numpy())
    test_auc = roc_auc(y_test.to_numpy(), p_test.to_numpy())

    pred_test = (p_test.to_numpy() >= threshold).astype(int)
    y_test_arr = y_test.to_numpy()
    tp = int(((pred_test == 1) & (y_test_arr == 1)).sum())
    fp = int(((pred_test == 1) & (y_test_arr == 0)).sum())
    tn = int(((pred_test == 0) & (y_test_arr == 0)).sum())
    fn = int(((pred_test == 0) & (y_test_arr == 1)).sum())
    accuracy = (tp + tn) / len(y_test_arr)
    baseline = max(y_test_arr.mean(), 1 - y_test_arr.mean())

    return {
        "seed": int(seed),
        "test_size": float(test_size),
        "threshold": float(threshold),
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "train_churn_rate_pct": float(y_train.mean() * 100),
        "test_churn_rate_pct": float(y_test.mean() * 100),
        "train_auc": float(train_auc),
        "test_auc": float(test_auc),
        "train_pseudo_r2": float(train_model.prsquared),
        "accuracy_pct": float(accuracy * 100),
        "baseline_pct": float(baseline * 100),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "recall": float(tp / (tp + fn)),
        "precision": float(tp / (tp + fp)) if (tp + fp) else float("nan"),
        "top_10pct": rank_capture(y_test_arr, p_test.to_numpy(), 0.10),
        "top_20pct": rank_capture(y_test_arr, p_test.to_numpy(), 0.20),
        "y_test": y_test_arr,
        "p_test": p_test.to_numpy(),
        "y_train": y_train.to_numpy(),
        "p_train": p_train.to_numpy(),
    }


def cross_val_auc(
    X: pd.DataFrame, y: pd.Series, n_splits: int = 5, seed: int = 42
) -> dict:
    """Out-of-fold ROC AUC from deterministic stratified K-fold cross-validation."""
    folds = stratified_folds(y.to_numpy(), n_splits=n_splits, seed=seed)
    fold_aucs = []
    for fold in range(n_splits):
        train_mask = folds != fold
        test_mask = folds == fold
        model = fit_logit(X.loc[train_mask], y.loc[train_mask])
        X_test = sm.add_constant(X.loc[test_mask], has_constant="add")
        p_test = model.predict(X_test)
        fold_aucs.append(roc_auc(y.loc[test_mask].to_numpy(), p_test.to_numpy()))

    return {
        "n_splits": int(n_splits),
        "seed": int(seed),
        "fold_aucs": [float(a) for a in fold_aucs],
        "mean_auc": float(np.mean(fold_aucs)),
        "sd_auc": float(np.std(fold_aucs, ddof=1)),
    }

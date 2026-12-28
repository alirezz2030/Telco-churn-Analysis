"""README must stay in sync with reports/key_metrics.json and the real-data artifacts.

The notebook exports every headline number to reports/key_metrics.json; the README
must quote those exported values, reference only figures that exist, keep the three
key charts at the top, and use consistent repository-link capitalization.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.md"
METRICS_PATH = ROOT / "reports" / "key_metrics.json"


def _norm(text: str) -> str:
    """Normalize unicode minus signs so numeric strings compare cleanly."""
    return text.replace("\u2212", "-").replace("\u2013", "-")


def _money2(value: float) -> str:
    return f"${value:,.2f}"


def _money0(value: float) -> str:
    return f"${value:,.0f}"


def _require(needle: str, haystack_norm: str, raw_haystack: str) -> None:
    if needle not in haystack_norm and needle not in raw_haystack:
        raise AssertionError(f"README is missing exported metric text: {needle!r}")


def test_metrics_file_exists_and_has_expected_structure():
    assert METRICS_PATH.exists(), "notebook must export reports/key_metrics.json"
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    for key in ("dataset", "eda", "tests", "supplementary", "model", "cost", "artifacts"):
        assert key in metrics, f"missing section {key!r} in key_metrics.json"
    assert metrics["dataset"]["clean_rows"] == 7043
    assert metrics["dataset"]["churned"] == 1869
    assert metrics["dataset"]["churn_rate_pct"] == 26.54
    assert len(metrics["tests"]) == 6
    assert metrics["model"]["n_predictors"] == 21
    assert len(metrics["model"]["coefficients"]) == 21
    assert metrics["model"]["monthly_charges_excluded"] is True
    assert metrics["model"]["vif_max_final"] == 2.79
    assert metrics["model"]["vif_candidate"]["max"] == 862.66
    assert len(metrics["model"]["vif_final"]) == 21
    assert len(metrics["cost"]["rows"]) == 2


def test_all_exported_artifacts_exist_on_disk():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    artifacts = metrics["artifacts"]
    for key in ("cleaned_csv", "cleaning_log", "statistical_tests_csv",
                "odds_ratios_csv", "model_summary_txt", "vif_csv", "cost_csv"):
        assert (ROOT / artifacts[key]).exists(), f"missing artifact {artifacts[key]}"
    assert artifacts["figures"] == [
        "01_overall_churn_rate.png",
        "02_churn_by_contract.png",
        "03_churn_by_internet_service.png",
        "04_tenure_by_churn.png",
        "05_monthly_charges_by_churn.png",
        "06_numeric_correlations.png",
        "07_model_roc_curve.png",
    ]
    for figure in artifacts["figures"]:
        assert (ROOT / "reports" / "figures" / figure).exists(), f"missing figure {figure}"


def test_readme_numbers_match_exported_metrics():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")
    readme_norm = _norm(readme)

    ds = metrics["dataset"]
    _require(f"{ds['clean_rows']:,}", readme_norm, readme)
    _require(f"{ds['churned']:,}", readme_norm, readme)
    _require(f"{ds['retained']:,}", readme_norm, readme)
    _require(f"{ds['churn_rate_pct']:.2f}%", readme_norm, readme)
    _require(f"{ds['churn_rate_pct']:.1f}%", readme_norm, readme)
    _require(f"{ds['total_charges_blank_raw']} blank", readme_norm, readme)
    _require(f"{ds['total_charges_zero_clean']} zero", readme_norm, readme)
    _require(f"{ds['tenure_mean']:.1f}", readme_norm, readme)
    _require(_money2(ds["monthly_min"]), readme_norm, readme)
    _require(_money2(ds["monthly_max"]), readme_norm, readme)
    _require(_money2(ds["monthly_mean"]), readme_norm, readme)
    _require(_money2(ds["monthly_median"]), readme_norm, readme)
    _require(_money2(ds["total_max"]), readme_norm, readme)
    _require(_money2(ds["total_mean"]), readme_norm, readme)

    # Synthetic fixture explanation (zero-TotalCharges 74 -> 73 reconciliation)
    syn = ds["synthetic"]
    _require(f"{syn['raw_rows']:,}", readme_norm, readme)
    _require(f"{syn['after_dedupe_rows']:,}", readme_norm, readme)
    _require(str(syn["duplicate_rows"]), readme_norm, readme)
    _require(f"{syn['zero_total_charges_raw']} zeros", readme_norm, readme)
    _require(f"{syn['zero_total_charges_after_dedupe']} after", readme_norm, readme)

    eda = metrics["eda"]
    # Contract
    for contract in ("Month-to-month", "One year", "Two year"):
        entry = eda["contract"][contract]
        _require(f"{entry['churn_rate_pct']:.1f}%", readme_norm, readme)
        _require(f"{entry['customers']:,}", readme_norm, readme)
        _require(f"{entry['churned']:,}", readme_norm, readme)
    _require(f"{eda['pooled_annual']['churn_rate_pct']:.1f}%", readme_norm, readme)
    _require(f"{eda['m2m_vs_pooled_annual_x']:.1f}×", readme_norm, readme)
    # Internet
    for internet in ("Fiber optic", "DSL", "No"):
        entry = eda["internet"][internet]
        _require(f"{entry['churn_rate_pct']:.1f}%", readme_norm, readme)
        _require(f"{entry['customers']:,}", readme_norm, readme)
        _require(f"{entry['churned']:,}", readme_norm, readme)
    # Payment + senior citizen
    _require(f"{eda['payment']['Electronic check']['churn_rate_pct']:.1f}%", readme_norm, readme)
    _require(f"{eda['senior_citizen']['1']['churn_rate_pct']:.1f}%", readme_norm, readme)
    _require(f"{eda['senior_citizen']['0']['churn_rate_pct']:.1f}%", readme_norm, readme)
    _require(f"{eda['senior_citizen']['1']['customers']:,}", readme_norm, readme)
    _require(f"{eda['senior_citizen']['1']['churned']:,}", readme_norm, readme)
    # Tenure
    _require(f"{eda['tenure_by_churn']['Yes']['mean']:.1f}", readme_norm, readme)
    _require(f"{eda['tenure_by_churn']['No']['mean']:.1f}", readme_norm, readme)
    for group in eda["tenure_groups"].values():
        _require(f"{group['churn_rate_pct']:.1f}%", readme_norm, readme)
    # Charges
    _require(f"${eda['charges_mean_diff']:.2f}", readme_norm, readme)
    _require(f"{eda['charges_mean_diff_pct']:.1f}%", readme_norm, readme)
    for side in ("Yes", "No"):
        _require(_money2(eda["charges_by_churn"][side]["mean"]), readme_norm, readme)
    # Service count + correlations
    _require(f"{eda['service_count']['1']['churn_rate_pct']:.1f}%", readme_norm, readme)
    _require(f"{eda['service_count']['0']['churn_rate_pct']:.1f}%", readme_norm, readme)
    _require(f"{eda['service_count']['6']['churn_rate_pct']:.1f}%", readme_norm, readme)
    conv = metrics["supplementary"]
    _require(f"{conv['service_count_chi2']:,.2f}", readme_norm, readme)
    _require(f"{conv['service_count_v']:.3f}", readme_norm, readme)
    _require(f"{abs(conv['service_count_spearman_rho']):.3f}", readme_norm, readme)
    _require(f"{eda['totalcharges_vs_implied_r']:.4f}", readme_norm, readme)
    _require(f"{eda['totalcharges_vs_tenure_r']:.3f}", readme_norm, readme)
    _require(f"{abs(eda['corr_with_churn']['tenure']):.3f}", readme_norm, readme)

    # Statistical tests: statistic, effect size and label for every exported test
    for test in metrics["tests"]:
        _require(test["statistic"], readme_norm, readme)
        if test["effect_size"] != "—":
            _require(test["effect_size"], readme_norm, readme)
        _require(test["effect_label"], readme_norm, readme)
    _require("Benjamini", readme, readme)
    _require("4.64 × 10⁻⁷", readme, readme)

    # Model
    model = metrics["model"]
    _require(f"{model['n_predictors']} predictors", readme_norm, readme)
    _require(f"{model['pseudo_r2']:.3f}", readme_norm, readme)
    _require(f"{model['train_auc']:.3f}", readme_norm, readme)
    _require(f"{model['test_auc']:.3f}", readme_norm, readme)
    _require(f"{model['cv_mean_auc']:.3f}", readme_norm, readme)
    _require(f"{model['cv_sd_auc']:.3f}", readme_norm, readme)
    _require(f"{model['cv_folds']}-fold", readme_norm, readme)
    _require(f"{model['n_train']:,}", readme_norm, readme)
    _require(f"{model['n_test']:,}", readme_norm, readme)
    _require(f"{model['accuracy_pct']:.1f}%", readme_norm, readme)
    _require(f"{model['baseline_pct']:.1f}%", readme_norm, readme)
    for key in ("tp", "fp", "tn", "fn"):
        _require(str(model[key]), readme_norm, readme)
    _require(f"{model['recall']:.3f}", readme_norm, readme)
    _require(f"{model['precision']:.3f}", readme_norm, readme)
    _require(f"{model['top10']['n_targeted']}", readme_norm, readme)
    _require(f"{model['top10']['capture_pct']:.1f}%", readme_norm, readme)
    _require(f"{model['top10']['precision_pct']:.1f}%", readme_norm, readme)
    _require(f"{model['top10']['lift']:.2f}×", readme_norm, readme)
    _require(f"{model['top20']['n_targeted']}", readme_norm, readme)
    _require(f"{model['top20']['capture_pct']:.1f}%", readme_norm, readme)
    _require(f"{model['top20']['precision_pct']:.1f}%", readme_norm, readme)
    _require(f"{model['top20']['lift']:.2f}×", readme_norm, readme)
    _require(f"{model['significant_bh_count']} of {model['n_predictors']}", readme_norm, readme)
    _require(f"{model['significant_raw_count']} of {model['n_predictors']}", readme_norm, readme)

    coefs = {c["feature"]: c for c in model["coefficients"]}
    for feature in model["significant_bh"]:
        entry = coefs[feature]
        _require(f"{entry['odds_ratio']:.3f}", readme_norm, readme)
        assert entry["significant_bh_0.05"] is True
    # Non-surviving coefficients highlighted in the README
    for feature in ("Dependents_Yes", "OnlineBackup_Yes"):
        entry = coefs[feature]
        _require(f"{entry['p_value']:.4f}", readme_norm, readme)
        _require(f"{entry['q_value_bh']:.4f}", readme_norm, readme)
        assert entry["significant_bh_0.05"] is False
        assert entry["significant_raw_0.05"] is False
    assert "MonthlyCharges" not in coefs
    assert coefs["InternetService_Fiber optic"]["significant_bh_0.05"] is True
    assert coefs["InternetService_No"]["significant_bh_0.05"] is True

    # VIF diagnostic: candidate top values and refitted maxima quoted in the README
    vif_candidate = model["vif_candidate"]
    for entry in vif_candidate["top"]:
        _require(f"{entry['vif']:.2f}", readme_norm, readme)
    _require(f"{vif_candidate['n_above_5']} of the {model['n_predictors'] + 1}", readme_norm, readme)
    _require(f"{model['vif_max_final']:.2f}", readme_norm, readme)
    for entry in model["vif_final"][:5]:
        _require(f"{entry['vif']:.2f}", readme_norm, readme)
    sens = model["sensitivity_drop_service_flags"]
    _require(f"{sens['n_predictors']} predictors", readme_norm, readme)
    _require(f"{sens['vif_max']:.2f}", readme_norm, readme)
    _require(f"{sens['fiber_odds_ratio']:.3f}", readme_norm, readme)

    # Cost table
    cost = metrics["cost"]
    for row in cost["rows"]:
        _require(f"+{row['months_saved']:.1f} months", readme_norm, readme)
        _require(_money2(row["avg_monthly_charge"]), readme_norm, readme)
        _require(_money2(row["value_per_customer"]), readme_norm, readme)
        _require(_money0(row["scenario_value"]), readme_norm, readme)
        _require(_money0(row["full_pool_value"]), readme_norm, readme)
        _require(f"{row['target_churn_rate_pct']:.1f}%", readme_norm, readme)
    _require(f"{cost['scenario_customers']}", readme_norm, readme)
    _require(f"{cost['m2m_customers']:,}", readme_norm, readme)
    for contract in ("Month-to-month", "One year", "Two year"):
        entry = cost["contracts"][contract]
        _require(_money2(entry["avg_monthly_charge"]), readme_norm, readme)
        _require(f"{entry['avg_tenure_months']:.1f}", readme_norm, readme)
        _require(f"{entry['median_tenure_months']:.1f}", readme_norm, readme)
        _require(f"{entry['churn_rate_pct']:.1f}%", readme_norm, readme)


def test_readme_charts_are_current_and_key_three_are_at_top():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")
    figures = metrics["artifacts"]["figures"]

    for figure in figures:
        assert figure in readme, f"README does not reference current figure {figure}"

    # Old synthetic-named figures must be gone from README and disk
    for stale in ("42pct", "1_7x_annual", "52pct_highest", "pay_5_more", "strongest_numeric_correlation"):
        assert stale not in readme, f"stale figure reference {stale!r} still in README"

    key_charts = [
        "reports/figures/02_churn_by_contract.png",
        "reports/figures/03_churn_by_internet_service.png",
        "reports/figures/04_tenure_by_churn.png",
    ]
    findings_heading = readme.index("## 📌 Key findings")
    for chart in key_charts:
        assert chart in readme, f"README does not embed key chart {chart}"
        assert readme.index(chart) < findings_heading, (
            f"key chart {chart} must appear at the top of the README, before Key findings"
        )


def test_readme_uses_consistent_repo_capitalization():
    readme = README_PATH.read_text(encoding="utf-8")
    assert "https://github.com/alirezz2030/Telco-churn-Analysis" in readme
    assert "https://colab.research.google.com/github/alirezz2030/Telco-churn-Analysis/" in readme
    assert "alirezz2030/telco-churn-analysis" not in readme
    assert "MyBinder" not in readme


def test_readme_has_no_stale_synthetic_claims():
    readme = README_PATH.read_text(encoding="utf-8")
    stale_strings = [
        "0.685",          # old synthetic test AUC
        "51.6%",          # old synthetic M2M churn
        "52.3%",          # old synthetic fiber churn
        "23 predictors",  # old synthetic predictor count
        "41.9% (419",     # old synthetic overall churn
        "0.047",          # old synthetic OnlineBackup p-value
        "0.7768",         # old collinear-model OnlineBackup p-value
        "0.8797",         # old collinear-model OnlineBackup q-value
        "simulated dataset",
        "synthetic / simulated dataset",
    ]
    for stale in stale_strings:
        assert stale not in readme, f"stale synthetic string {stale!r} still in README"

    # The real-data provenance and real online-backup result must be explicit
    assert "IBM Telco Customer Churn" in readme
    assert "7,043" in readme
    assert "26.5%" in readme
    assert "0.1397" in readme
    assert "p = 0.1397 (q = 0.1834)" in readme
    assert "does not replicate" in readme

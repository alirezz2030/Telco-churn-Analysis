# 📉 Telco Customer Churn Analysis

**Business question:** Which customer characteristics are associated with churn in this (simulated) telecom dataset?

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-blue?style=for-the-badge&logo=python" alt="Python 3.14">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter" alt="Jupyter Notebook">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="MIT License"></a>
  <a href="https://colab.research.google.com/github/alirezz2030/telco-churn-analysis/blob/main/notebooks/01_customer_churn_analysis.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>

> **⚠️ Data provenance:** This project uses a **synthetic / simulated dataset** created for portfolio purposes. It is **not** real customer data, and it is **not** the IBM Telco Customer Churn dataset. Data-quality problems were injected on purpose so the cleaning workflow can be demonstrated. All findings describe this simulation only.

---

## 📌 Key findings (results first)

All numbers below come from the executed notebook (`notebooks/01_customer_churn_analysis.ipynb`) on **1,000 unique customers**, with a **churn rate of 41.9% (419/1,000)**.

| # | Finding | Evidence from this dataset |
|---|---------|----------------------------|
| 1 | **Month-to-month contracts churn far more than annual contracts** | 51.6% (288/558) vs 29.8% (48/161) one-year and 29.5% (77/261) two-year — **1.7×** pooled annual churn (29.6%). χ²(2) = 47.67, p < 0.0001, Cramér's V = **0.22 (small)**. 20 customers with missing contract are kept as `Unknown` (30.0% churn) and excluded from this comparison. |
| 2 | **Fiber optic customers churn most** | 52.3% (235/449) vs 34.5% DSL (142/411) and 30.0% no internet (42/140). χ²(2) = 37.36, p < 0.0001, V = **0.19 (small)**. The data cannot say *why*. |
| 3 | **Churn is concentrated in the first year** | Median tenure 10 months (churned) vs 19 months (retained); mean 18.7 vs 24.3 (≈1.3× mean, 1.9× median). 53.0% churn in the 0–12 month group vs 31.7–34.6% later. Rank-biserial = −0.21 (small). |
| 4 | **Monthly charges differ only slightly** | $61.21 vs $56.25 (+$4.96, 8.8%), Cohen's d = **0.24 (small)**. **Not significant** in the multivariable model (p = 0.667) — price is not a proven driver here. |
| 5 | **Senior citizens churn more often, but the raw association is negligible** | 50.9% (83/163) vs 40.1% (336/837), p = 0.0137, Cramér's V = **0.08**. In the regression: OR = 1.74 (p = 0.003) after controls. |
| 6 | **"More services = more loyalty" is NOT supported** | Spearman ρ = **+0.07** (p = 0.030 — opposite direction and negligible); chi-square across service-count groups p = 0.286. Do not use this claim. |
| 7 | **The logistic model is weak** | 23 predictors, **pseudo R² = 0.118**, **test AUC = 0.685**, accuracy 61.0% vs 58.0% majority baseline. Useful for direction, not for automated decisions. |

<p align="center">
  <img src="reports/figures/02_month_to_month_churn_1_7x_annual.png" width="48%" alt="Month-to-month churn is 1.7x higher than annual contracts">
  <img src="reports/figures/03_fiber_optic_churn_52pct_highest.png" width="48%" alt="Fiber optic customers churn most at 52.3%">
</p>
<p align="center">
  <img src="reports/figures/04_churned_customers_leave_earlier.png" width="72%" alt="Churned customers leave earlier: median tenure 10 vs 19 months">
</p>

### Model summary (all 23 predictors, train/test split)

- **Predictors:** tenure, MonthlyCharges, SeniorCitizen, gender, Partner, Dependents, PhoneService, MultipleLines, six value-added services, PaperlessBilling, Contract, InternetService, PaymentMethod.
- **`TotalCharges` is excluded** because it correlates **0.99** with `tenure × MonthlyCharges` (multicollinearity).
- **Pseudo R² = 0.118**; 7 of 23 predictors significant at α = 0.05: Contract Two year (OR 0.32), Contract One year (OR 0.37), Fiber optic (OR 2.32), OnlineSecurity_Yes (OR 0.49), tenure (OR 0.98 per month), SeniorCitizen (OR 1.74), OnlineBackup_Yes (OR 1.36, p = 0.047 — borderline, likely noise).
- **Holdout (stratified 20%, n = 200, seed 42):** train AUC 0.732, **test AUC 0.685**, accuracy 61.0% vs 58.0% majority baseline; TP 40, FP 34, TN 82, FN 44 (recall 0.48).
- **Honest read:** explanatory and directionally sensible at best — **not** a production churn scorer, and not evidence of causation.

### Statistical tests

| Test | Comparison | Statistic | p-value | Effect size | Label |
|---|---|---|---|---|---|
| Chi-square | Contract type vs churn (n = 980, Unknown excluded) | χ²(2) = 47.67 | < 0.0001 | Cramér's V = 0.221 | Small |
| Chi-square | Internet service vs churn (n = 1,000) | χ²(2) = 37.36 | < 0.0001 | Cramér's V = 0.193 | Small |
| Welch t-test | MonthlyCharges: churned vs retained | t = 3.74 | 0.0002 | Cohen's d = 0.237 | Small |
| Mann–Whitney U | Tenure: churned vs retained | U = 96,241 | < 0.0001 | Rank-biserial = −0.209 | Small |
| Chi-square | Senior citizen vs churn | χ²(1) = 6.07 | 0.0137 | Cramér's V = 0.078 | Negligible |
| Spearman | Total services (0–6) vs churn | ρ = 0.069 | 0.0301 | — | Negligible |

Full tables: [`reports/statistical_tests.csv`](reports/statistical_tests.csv), [`reports/logistic_regression_summary.txt`](reports/logistic_regression_summary.txt), [`reports/logistic_regression_odds_ratios.csv`](reports/logistic_regression_odds_ratios.csv).

---

## ✅ Recommendations — hypotheses to test, not proven effects

These are **candidate hypotheses** derived from observed associations. None has been tested causally, and no impact percentage should be treated as a forecast.

| Priority | Hypothesis / action | Evidence from this analysis | How to test it |
|---|---|---|---|
| 1 | Test migration offers from month-to-month to annual contracts | 51.6% vs 29.6% pooled annual churn (V = 0.22); regression OR 0.32 for two-year | Randomised pilot: offer a discount to a random subset of month-to-month customers; compare churn vs control after 6–12 months |
| 2 | Investigate the fiber-optic experience (support, install, pricing) | Fiber churn 52.3% vs DSL 34.5% / none 30.0%; model OR 2.32 | Survey + support-ticket analysis; compare fiber cohorts; pilot support improvements |
| 3 | Strengthen first-90-day onboarding | 53.0% churn at 0–12 months vs 31.7–34.6% later; median tenure 10 vs 19 months | Pilot onboarding journey on new customers; measure 90-day and 12-month churn vs control |
| 4 | Include senior citizens in retention outreach | 50.9% vs 40.1% churn (p = 0.0137); model OR 1.74 (p = 0.003); raw V = 0.08 | Test assisted/phone support offer on a randomised segment |
| 5 | Do **not** lead with broad price cuts based on this data | Churned customers pay only $4.96 more/month (d = 0.24); MonthlyCharges non-significant in the model (p = 0.667) | Test targeted discounts only if a pilot shows incremental retention |

### Illustrative scenario (arithmetic only — not a causal forecast)

If **20% of the 558 month-to-month customers (112 customers)** moved to annual plans **and** then churned at the observed annual-contract rate (29.6%) instead of the observed month-to-month rate (51.6%), overall churn would fall from **41.9% to about 39.4% (−2.5 percentage points)** — roughly 25 fewer churners per 1,000 customers. This assumes the annual-contract rate applies causally to switchers, which the data cannot verify (selection effects are likely). Treat it as hypothesis sizing only.

---

## 🧾 Data source

- **File:** `data/raw/telco_customer_churn.csv` — 1,015 rows × 21 columns.
- **Origin:** a **synthetic/simulated sample generated for this portfolio project**. It is not real customer data and not the IBM Telco dataset. Customer IDs follow a simple synthetic pattern (`7500-000`, `7499-001`, …), the sample has exactly 1,000 unique customers, and the churn rate is 41.9% (the real IBM Telco dataset is ~26.5%).
- **Deliberate data-quality issues injected into the raw file:**
  - 15 exact duplicate rows (all 15 are duplicated `customerID`s) → 1,000 unique customers after removal
  - `TotalCharges` stored as text with surrounding whitespace (51 values) and 30 empty fields
  - 18 lowercase `month-to-month` contract labels and 20 uppercase `ELECTRONIC CHECK` payment labels
  - missing values: Contract 21 → 20 after dedupe; OnlineSecurity 20; TechSupport 20; TotalCharges 30
  - 3 negative tenure values (−5)
  - 4 `MonthlyCharges` sentinel values of 0.01 and 1 of 999.99
  - 73 `TotalCharges` values of 0.0 (left as-is; they make `TotalCharges` noisy, which is one reason it is excluded from the model)
- **Cleaned output:** `data/processed/telco_customer_churn_cleaned.csv` — 1,000 rows × 22 columns, regenerated by the notebook.

### How the messy data is handled

Every change is recorded in [`reports/cleaning_log.txt`](reports/cleaning_log.txt) and enforced by `validate_clean_data()` asserts (no missing values, no duplicate IDs, `tenure ≥ 0`, `MonthlyCharges` in [10, 200], canonical categories only).

| Issue | Rule used | Why |
|---|---|---|
| Category casing variants | Case-insensitive mapping to canonical labels (`Month-to-month`, `DSL`, `Fiber optic`, `Electronic check`, …) | Preserves acronyms/hyphenation; only changed values are logged |
| Missing `Contract` (20) | Kept as `"Unknown"` category; excluded from contract comparisons | Avoids inflating the headline month-to-month group by mode-filling |
| Missing `OnlineSecurity` / `TechSupport` (20 each) | `"No internet service"` when `InternetService == No`; otherwise mode among internet subscribers (`No`) | Consistent with the existing `"No internet service"` category |
| Missing `TotalCharges` (30) | `tenure × MonthlyCharges` | Correlates 0.99 with billed totals — far better than a global median |
| Negative `tenure` (3) | `round(TotalCharges / MonthlyCharges)` → 9, 12, 17 | Billing-implied estimate instead of blind `abs()` |
| Implausible `MonthlyCharges` (5) | `TotalCharges / tenure` when plausible, else median of same `InternetService` group | Repairs sentinels (0.01) and typo (999.99) instead of IQR-capping to 160.13 with a negative lower bound |
| Duplicates | Drop exact duplicate rows, then drop remaining duplicate `customerID`s (keep first) | One row per customer; checked by assertion |

---

## 📖 Data dictionary

| Column | Type | Description / allowed values |
|---|---|---|
| `customerID` | string | Unique synthetic customer identifier (`7500-000`, `7499-001`, …) |
| `gender` | category | `Female`, `Male` |
| `SeniorCitizen` | int (0/1) | 1 if senior citizen, else 0 |
| `Partner` | category | `Yes`, `No` — lives with a partner |
| `Dependents` | category | `Yes`, `No` — has dependents |
| `tenure` | int | Months with the company (cleaned range 1–72) |
| `PhoneService` | category | `Yes`, `No` |
| `MultipleLines` | category | `Yes`, `No`, `No phone service` |
| `InternetService` | category | `DSL`, `Fiber optic`, `No` |
| `OnlineSecurity` | category | `Yes`, `No`, `No internet service` |
| `OnlineBackup` | category | `Yes`, `No`, `No internet service` |
| `DeviceProtection` | category | `Yes`, `No`, `No internet service` |
| `TechSupport` | category | `Yes`, `No`, `No internet service` |
| `StreamingTV` | category | `Yes`, `No`, `No internet service` |
| `StreamingMovies` | category | `Yes`, `No`, `No internet service` |
| `Contract` | category | `Month-to-month`, `One year`, `Two year`, `Unknown` (cleaned; `Unknown` = originally missing) |
| `PaperlessBilling` | category | `Yes`, `No` |
| `PaymentMethod` | category | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` |
| `MonthlyCharges` | float | Monthly bill in USD (cleaned range $18.00–$119.29) |
| `TotalCharges` | float | Cumulative billed amount in USD (numeric after cleaning; missing filled as `tenure × MonthlyCharges`) |
| `Churn` | category | `Yes`, `No` — target |
| `Churn_binary` | int (0/1) | `1` if `Churn == Yes`, else `0` (created for modeling) |

---

## 🔬 Method (notebook walkthrough)

The notebook (`notebooks/01_customer_churn_analysis.ipynb`) is fully executed with visible outputs and covers:

1. **Data quality & cleaning** — inspection, canonical category mapping, transparent imputation/repair rules, cleaning log, hard validation assertions
2. **Exploratory analysis** — 6 charts, each followed by a takeaway written from that chart's printed numbers
3. **Feature creation** — tenure groups, service count (used to actually test the "more services" claim), above-median charge flag
4. **Statistical tests** — chi-square, Welch t-test, Mann–Whitney U, Spearman correlation, with effect sizes
5. **Logistic regression** — 23 predictors, explicit design matrix with `assert` on expected columns, TotalCharges dropped for multicollinearity, stratified train/test split, ROC AUC and confusion matrix
6. **Findings, recommendations (as hypotheses) and limitations**

### ⚠️ Limitations

- **Synthetic data:** 1,000 simulated customers with sequential IDs and 41.9% churn. Findings describe this simulation only and do not generalise to real telecom customers or markets.
- **Observational / cross-sectional:** all results are associations, not causal effects. Satisfaction, usage, competitor offers, discounts, service quality and region are not in the data.
- **Small effects:** with n = 1,000, statistical significance does not imply practical importance; multiple tests were run without correction, and the borderline OnlineBackup result (p = 0.047) may be chance.
- **Weak, simple model:** pseudo R² = 0.118, test AUC = 0.685; no interactions, non-linear terms, calibration, cross-validation or cost-based threshold tuning.
- **Cleaning assumptions:** 20 unknown contracts excluded from contract comparisons; missing service flags imputed conditionally; 3 negative tenures, 5 implausible MonthlyCharges and 30 missing TotalCharges repaired with documented rules; 73 zero `TotalCharges` values left as-is (TotalCharges excluded from the model).
- **No time dimension:** cannot examine trends, seasonality or churn timing.

---

## 📁 Repository structure

```
telco-churn-analysis/
│
├── data/
│   ├── raw/
│   │   └── telco_customer_churn.csv              # Raw messy synthetic sample (1,015 rows)
│   └── processed/
│       └── telco_customer_churn_cleaned.csv      # Cleaned dataset (1,000 rows, 22 columns)
│
├── notebooks/
│   └── 01_customer_churn_analysis.ipynb          # Main analysis notebook (narrative + code + outputs)
│
├── src/
│   └── cleaning.py                               # Reusable cleaning + validation module
│
├── tests/
│   ├── conftest.py
│   └── test_cleaning.py                          # 4 pytest tests for cleaning rules & invariants
│
├── reports/
│   ├── cleaning_log.txt                          # Full audit trail of cleaning changes
│   ├── statistical_tests.csv                     # Test statistics, p-values, effect sizes
│   ├── logistic_regression_summary.txt           # Model statistics output
│   ├── logistic_regression_odds_ratios.csv       # Coefficients, p-values, odds ratios
│   └── figures/                                  # 6 charts, named by their message
│       ├── 01_overall_churn_rate_42pct.png
│       ├── 02_month_to_month_churn_1_7x_annual.png
│       ├── 03_fiber_optic_churn_52pct_highest.png
│       ├── 04_churned_customers_leave_earlier.png
│       ├── 05_churned_customers_pay_5_more_monthly.png
│       └── 06_tenure_is_strongest_numeric_correlation.png
│
├── requirements.txt                              # Pinned runtime + notebook dependencies
├── requirements-dev.txt                          # Adds pytest
├── LICENSE                                       # MIT
├── .gitignore
└── README.md
```

---

## 🚀 Getting started

### Option A — run locally

```bash
git clone https://github.com/alirezz2030/telco-churn-analysis.git
cd telco-churn-analysis
python -m pip install -r requirements.txt

# Execute the notebook end-to-end (regenerates CSV, log, reports and charts)
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_customer_churn_analysis.ipynb

# Run the cleaning tests
python -m pytest -q
```

Tested with **Python 3.14.7**; `requirements.txt` pins exact package versions.

### Option B — run in Google Colab (no local install)

Click the **Open in Colab** badge at the top. The notebook's setup cell detects Colab, and if the data file is not already present it clones this repository (`git clone --depth 1 https://github.com/alirezz2030/telco-churn-analysis.git`) into `/content/telco-churn-analysis`, changes into it, and adds the project root to `sys.path` so `src/cleaning.py` and `data/` are available. You can also paste the same clone command (`!git clone https://github.com/alirezz2030/telco-churn-analysis.git`) into a Colab cell manually.

---

## 📊 All charts

| Chart | Message |
|---|---|
| `01_overall_churn_rate_42pct.png` | Overall churn rate is 41.9% (419/1,000) in this simulated sample |
| `02_month_to_month_churn_1_7x_annual.png` | Month-to-month churn (51.6%) is 1.7× annual-contract churn (29.6%) |
| `03_fiber_optic_churn_52pct_highest.png` | Fiber optic customers churn at 52.3% — the highest of the three internet groups |
| `04_churned_customers_leave_earlier.png` | Churned customers leave earlier: median tenure 10 vs 19 months |
| `05_churned_customers_pay_5_more_monthly.png` | Churned customers pay $4.96 more per month — a small effect (d = 0.24) |
| `06_tenure_is_strongest_numeric_correlation.png` | Tenure has the strongest numeric correlation with churn (r = −0.14) |

---

## 👤 Author

**Alireza ("Ali Rezz")** — Data Analyst / Python & Django Developer

- GitHub: [github.com/alirezz2030](https://github.com/alirezz2030)
- LinkedIn: [linkedin.com/in/narimannamjo](https://www.linkedin.com/in/narimannamjo) — the same profile linked from the GitHub account

---

## 📄 License

This project is open-source and available under the **MIT License** — see [`LICENSE`](LICENSE).

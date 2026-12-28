# 📉 Telco Customer Churn Analysis

**Business question:** Which customer characteristics are associated with churn in the IBM Telco Customer Churn dataset, and where should a retention team focus?

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-blue?style=for-the-badge&logo=python" alt="Python 3.14">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter" alt="Jupyter Notebook">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="MIT License"></a>
  <a href="https://colab.research.google.com/github/alirezz2030/Telco-churn-Analysis/blob/main/notebooks/01_customer_churn_analysis.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>

> **✅ Data provenance — real public dataset:** This analysis now runs on the **IBM Telco Customer Churn** dataset — **7,043 customers × 21 columns**, **1,869 churners (26.5%)** — a widely used public dataset distributed by IBM ([`Telco-Customer-Churn.csv`](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv), also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) as `blastchar/telco-customer-churn`). It is real, public benchmark data, **not** data collected by the author and **not** a simulation. The earlier synthetic messy sample is kept **only** as a fixture for cleaning unit tests (`data/raw/telco_customer_churn_synthetic.csv`) and is never used for the findings below.

---

## 📊 Key charts (real IBM Telco data)

<p align="center">
  <img src="reports/figures/02_churn_by_contract.png" width="48%" alt="Churn by contract: month-to-month 42.7%, one year 11.3%, two year 2.8%">
  <img src="reports/figures/03_churn_by_internet_service.png" width="48%" alt="Churn by internet service: fiber optic 41.9%, DSL 19.0%, no internet 7.4%">
</p>
<p align="center">
  <img src="reports/figures/04_tenure_by_churn.png" width="72%" alt="Churned customers leave earlier: median tenure 10 vs 38 months">
</p>

---

## 📌 Key findings (results first)

All numbers below come from the executed notebook (`notebooks/01_customer_churn_analysis.ipynb`) on the **real IBM Telco dataset: 7,043 unique customers, churn rate 26.5% (1,869 of 7,043; 26.54%), 5,174 retained**. Every number is exported to [`reports/key_metrics.json`](reports/key_metrics.json) before the README is written, and a test keeps the two in sync.

| # | Finding | Evidence from the real data |
|---|---------|-----------------------------|
| 1 | **Month-to-month contracts churn far more than annual contracts** | **42.7%** (1,655/3,875) vs **11.3%** (166/1,473) one-year and **2.8%** (48/1,695) two-year; pooled annual **6.8%** (214/3,168) → month-to-month is **6.3×** higher. χ²(2) = 1,184.60, Cramér's V = **0.410 (moderate)**; BH q < 0.0001. |
| 2 | **Fiber optic customers churn most — and the model signal is strong after fixing collinearity** | **41.9%** (1,297/3,096) vs **19.0%** DSL (459/2,421) and **7.4%** no internet (113/1,526). χ²(2) = 732.31, V = **0.322 (moderate)**. The candidate 22-predictor model was severely collinear (`MonthlyCharges` VIF **862.66**, Fiber optic VIF **148.26**), producing a misleading Fiber OR of 5.58 (raw p = 0.032, BH q = 0.089). After dropping `MonthlyCharges`, maximum VIF is **2.79** (Fiber VIF **2.01**) and Fiber optic **OR = 2.465** (p < 0.0001, **BH q < 0.0001**) — it clearly survives correction. |
| 3 | **Churn is concentrated in the first year** | Median tenure **10 months** (churned) vs **38 months** (retained); mean **18.0** vs **37.6**. Churn falls from **47.4%** (0–12 months) to **28.7%**, **20.4%** and **9.5%** (49–72 months). Mann–Whitney U = 2,515,538; rank-biserial = **−0.480**. |
| 4 | **Churned customers pay more per month, but price is collinear with plan mix** | $74.44 vs $61.27 per month (**+$13.18**, **+21.5%**), Cohen's d = **0.446 (small)**. `MonthlyCharges` is nearly a deterministic function of internet type plus add-on service flags: candidate-model VIF = **862.66**, so it is dropped from the final regression. The raw gap is descriptive; the model does **not** isolate an independent price effect. |
| 5 | **Senior citizens churn more often and this survives correction** | **41.7%** (476/1,142) vs **23.6%** (1,393/5,901); χ²(1) = 159.43, V = **0.150 (small)**. Model OR = **1.241** (p = 0.0110, **q = 0.0165**). |
| 6 | **Electronic-check payers churn more — and the model confirms it** | Electronic check **45.3%** (1,071/2,365) vs 15.2%–19.1% for the other payment methods. Model OR = **1.369** (p = 0.0009, **q = 0.0014**). |
| 7 | **"More services = more loyalty" is not a clean ladder** | Churn is 21.4% with 0 services, **45.8%** with 1 service, 35.8% with 2, then 27.4%, 22.3%, 12.4% and **5.3%** with 6. Spearman ρ = **−0.060** (negligible; significance is driven by n = 7,043); χ²(6) = 390.94, V = 0.236. Service mix is confounded with plan type. |
| 8 | **The logistic model ranks customers well, not perfectly** | 21 predictors, **pseudo R² = 0.282**; holdout **AUC = 0.839** (1,409 test customers), **5-fold CV AUC = 0.843 ± 0.008** (folds 0.834–0.854). **14 of 21** coefficients survive BH. Fiber optic is one of them (OR **2.465**, q < 0.0001); `OnlineBackup` is **not** (p = 0.1397, q = 0.1834). |
| 9 | **The contract gap has a dollar size** | A 20% month-to-month migration (775 customers) is sized at **$1,210,316** (one-year) or **$1,822,584** (two-year) of illustrative lifetime revenue — arithmetic, not a causal forecast (cost table below). |

### Model summary (21 predictors on the real file)

- **Predictors (21):** tenure, SeniorCitizen, gender, Partner, Dependents, PhoneService, MultipleLines, six value-added services, PaperlessBilling, Contract (one year, two year vs month-to-month), InternetService (Fiber optic, No vs DSL), PaymentMethod (three dummies vs Bank transfer). `MonthlyCharges` is excluded after the VIF diagnostic (candidate-model VIF **862.66**); `TotalCharges` is excluded because it correlates **0.9996** with `tenure × MonthlyCharges` (and 0.826 with tenure alone).
- **Why 21 and not 22:** `MonthlyCharges` is removed from the default model after the VIF check, and `Contract_Unknown` is added **only** when the cleaned data actually contains `Unknown` contracts. The synthetic fixture has 20, so its test matrix has 22 columns; the real IBM file has none, so the real model has 21 predictors and no all-zero column. (`build_design_matrix()` adds the dummy conditionally and asserts there are no missing or constant columns.)
- **VIF diagnostic (computed from the checked-in design matrix):** in the 22-predictor candidate with `MonthlyCharges`, VIFs are `MonthlyCharges` **862.66**, Fiber optic **148.26**, `InternetService_No` **104.13**, `PhoneService_Yes` **34.86**, `StreamingMovies_Yes` **24.11** and `StreamingTV_Yes` **24.05**; 11 of 22 predictors exceed 5. These are even larger than the 23.3 / 8.2 summary figures sometimes quoted, which strengthens the case for the fix. After dropping `MonthlyCharges`, the refitted 21-predictor model has maximum VIF **2.79** (next highest: `InternetService_No` 2.70, Contract Two year 2.61, Fiber optic **2.01**, Electronic check 1.97). As a sensitivity check, dropping the eight service flags instead (14 predictors, keeping `MonthlyCharges`) gives maximum VIF **7.85** and Fiber optic OR **2.379** (BH q < 0.0001), so the fiber conclusion is robust to either remedy. Full before/after table: [`reports/vif_multicollinearity.csv`](reports/vif_multicollinearity.csv).
- **Full-sample model:** pseudo R² = **0.282**. **14 of 21** coefficients are significant at raw p < 0.05, and the same **14 of 21** survive Benjamini–Hochberg correction (q < 0.05): tenure (OR 0.966), Fiber optic (2.465), Contract Two year (0.258), Contract One year (0.513), InternetService_No (0.448), PaperlessBilling (1.402), OnlineSecurity (0.696), TechSupport (0.717), PhoneService (0.612), MultipleLines (1.349), StreamingMovies (1.325), StreamingTV (1.307), Electronic check (1.369), SeniorCitizen (1.241). Details below.
- **Holdout (stratified 20%, seed 42):** 5,634 train / 1,409 test customers; train AUC **0.847**, test AUC **0.839**; accuracy **79.6%** vs **73.5%** majority-class baseline; TP 197, FP 110, TN 925, FN 177 (recall 0.527, precision 0.642).
- **5-fold stratified cross-validated AUC:** **0.843 ± 0.008** (folds 0.834, 0.854, 0.839, 0.842, 0.843) — consistent with the single holdout split, and uses every customer once for validation.
- **What AUC ≈ 0.84 means for a retention team:** a randomly chosen churner has about an **84% chance** of being scored riskier than a randomly chosen stayer. In the holdout, targeting the **top 20% by risk (282 customers)** captures **50.0% of all churners** (187 of 374) at **66.3% precision** and **2.50× lift** over the base rate; the top 10% (141 customers) captures **29.7%** at **78.7% precision** (2.97× lift). The default 0.5 cutoff catches only 52.7% of churners, so use the ranking with a capacity-based threshold, not 0.5.
- **Honest read:** useful for prioritisation and hypothesis generation, not a production churn oracle and not evidence of causation.

---

## 🧪 Statistical tests — Benjamini–Hochberg corrected

Six tests form one family; p-values are adjusted with **Benjamini–Hochberg FDR** (`q_value_bh`). **All six tests survive correction** (all q < 0.0001; the largest is the service-count q = 4.64 × 10⁻⁷). Effect sizes are reported because with n = 7,043 statistical significance is cheap.

| Test | Comparison | Statistic | p-value | BH q-value | Effect size | Label |
|---|---|---|---:|---:|---|---|
| Chi-square | Contract type vs churn (n = 7,043) | χ²(2) = 1,184.60 | < 0.0001 | < 0.0001 | Cramér's V = 0.410 | Moderate |
| Chi-square | Internet service vs churn (n = 7,043) | χ²(2) = 732.31 | < 0.0001 | < 0.0001 | Cramér's V = 0.322 | Moderate |
| Welch t-test | MonthlyCharges: churned vs retained | t = 18.41 | < 0.0001 | < 0.0001 | Cohen's d = 0.446 | Small |
| Mann–Whitney U | Tenure: churned vs retained | U = 2,515,538 | < 0.0001 | < 0.0001 | Rank-biserial = −0.480 | Small |
| Chi-square | Senior citizen vs churn (n = 7,043) | χ²(1) = 159.43 | < 0.0001 | < 0.0001 | Cramér's V = 0.150 | Small |
| Spearman correlation | Total services (0–6) vs churn | ρ = −0.060 | < 0.0001 | 4.64 × 10⁻⁷ | — | Negligible |

Supplementary service-count chi-square across the seven groups (0–6): χ²(6) = 390.94, p = 2.47 × 10⁻⁸¹, V = 0.236. Full table with raw p and q values: [`reports/statistical_tests.csv`](reports/statistical_tests.csv).

**What this means in plain language**
- **Contract type has the strongest categorical association** (V = 0.41, moderate): month-to-month 42.7% vs one-year 11.3% vs two-year 2.8%.
- **Internet service also matters** (V = 0.32, moderate): fiber optic 41.9% vs DSL 19.0% vs no internet 7.4%. After fixing collinearity, the model confirms a strong adjusted fiber association (OR 2.465, q < 0.0001). The data cannot say *why*.
- **Churned customers have much shorter tenure** (median 10 vs 38 months; rank-biserial = −0.48).
- **Churned customers pay more per month** ($74.44 vs $61.27; d = 0.45, small) — but `MonthlyCharges` is collinear with plan/service flags (candidate VIF 862.66) and excluded from the final model, so the model does not isolate an independent price effect.
- **Senior citizens churn more often** (41.7% vs 23.6%, V = 0.15 small) and remain significant after controls (model OR 1.241, q = 0.0165).
- **"More services = more loyalty" is not supported as a clean story:** the 1-service group churns most (45.8%, heavily fiber-optic-only subscribers), and Spearman ρ = −0.06 is negligible.

---

## 🔬 Logistic regression results

The final model is fit on all 7,043 customers with **21 explicit predictors** (reference groups: Contract = Month-to-month, InternetService = DSL, PaymentMethod = Bank transfer (automatic), gender = Female, Partner/Dependents/PaperlessBilling = No; service flags are 1 = subscribed). `MonthlyCharges` is excluded after the VIF diagnostic, and `TotalCharges` remains excluded as collinear with `tenure × MonthlyCharges`. `build_design_matrix()` asserts every expected column exists, there are no missing values, no constant columns, no unexpected categories, no `TotalCharges`, and no `MonthlyCharges` in the default model; `tests/test_modeling.py` verifies these assertions and the VIF before/after check.

### Multicollinearity check — before and after dropping `MonthlyCharges`

VIFs are computed from the checked-in 7,043-row design matrix with an intercept. The initial 22-predictor candidate is severely collinear:

| Model | Predictor | VIF |
|---|---|---:|
| Candidate (22 predictors, includes MonthlyCharges) | `MonthlyCharges` | 862.66 |
| Candidate (22 predictors, includes MonthlyCharges) | `InternetService_Fiber optic` | 148.26 |
| Candidate (22 predictors, includes MonthlyCharges) | `InternetService_No` | 104.13 |
| Candidate (22 predictors, includes MonthlyCharges) | `PhoneService_Yes` | 34.86 |
| Candidate (22 predictors, includes MonthlyCharges) | `StreamingMovies_Yes` | 24.11 |
| Candidate (22 predictors, includes MonthlyCharges) | `StreamingTV_Yes` | 24.05 |
| **Final (21 predictors, MonthlyCharges dropped)** | tenure | **2.79** |
| **Final (21 predictors, MonthlyCharges dropped)** | `InternetService_No` | **2.70** |
| **Final (21 predictors, MonthlyCharges dropped)** | Contract Two year | **2.61** |
| **Final (21 predictors, MonthlyCharges dropped)** | `InternetService_Fiber optic` | **2.01** |
| **Final (21 predictors, MonthlyCharges dropped)** | `PaymentMethod_Electronic check` | **1.97** |

11 of the 22 candidate predictors have VIF > 5. Dropping `MonthlyCharges` brings **every** VIF below 3 (maximum **2.79**). The actual checked-in data yield VIFs far above the 23.3 / 8.2 summary numbers sometimes quoted; the diagnosis is the same and the refit resolves it. A sensitivity refit that drops the eight service flags instead leaves `MonthlyCharges` at VIF **7.85** (under the common 10 cutoff) and gives Fiber optic OR **2.379** (BH q < 0.0001), so the fiber result is not an artifact of choosing `MonthlyCharges` as the dropped term.

**Why the old fiber result was misleading:** in the 22-predictor candidate, Fiber optic had OR 5.585, raw p = 0.0323 and BH q = 0.0889. With VIF **148.26** on Fiber and **862.66** on `MonthlyCharges`, that coefficient and standard error were unstable. After dropping `MonthlyCharges`, Fiber optic has VIF **2.01**, **OR 2.465**, p < 0.0001 and **BH q < 0.0001**. The earlier "does not survive correction" statement was an artifact of collinearity, not a robust finding.

### Coefficients that survive Benjamini–Hochberg correction (q < 0.05) within the 21-predictor family

| Predictor | Odds ratio | Raw p | BH q | Interpretation (holding the other variables constant) |
|---|---:|---:|---:|---|
| Tenure (per additional month) | 0.966 | < 0.0001 | < 0.0001 | Lower odds of churn per month (≈ 3.4% lower per month) |
| Internet service: Fiber optic (vs DSL) | 2.465 | < 0.0001 | < 0.0001 | Higher odds; stable after removing collinear `MonthlyCharges` |
| Contract: Two year (vs Month-to-month) | 0.258 | < 0.0001 | < 0.0001 | Much lower odds of churn |
| Contract: One year (vs Month-to-month) | 0.513 | < 0.0001 | < 0.0001 | Lower odds of churn |
| Internet service: No (vs DSL) | 0.448 | < 0.0001 | < 0.0001 | Lower odds |
| PaperlessBilling: Yes | 1.402 | < 0.0001 | < 0.0001 | Higher odds (likely a proxy for customer/plan mix) |
| OnlineSecurity: Yes | 0.696 | < 0.0001 | < 0.0001 | Lower odds |
| TechSupport: Yes | 0.717 | 0.0001 | 0.0002 | Lower odds |
| PhoneService: Yes | 0.612 | 0.0001 | 0.0003 | Lower odds |
| MultipleLines: Yes | 1.349 | 0.0001 | 0.0003 | Higher odds after controls |
| StreamingMovies: Yes | 1.325 | 0.0004 | 0.0007 | Higher odds |
| StreamingTV: Yes | 1.307 | 0.0008 | 0.0014 | Higher odds |
| PaymentMethod: Electronic check | 1.369 | 0.0009 | 0.0014 | Higher odds |
| SeniorCitizen (1 vs 0) | 1.241 | 0.0110 | 0.0165 | Higher odds |

**Not significant after correction (7 predictors):** `Dependents_Yes` (OR 0.846, **p = 0.0621, q = 0.0869**), `OnlineBackup_Yes` (OR 0.893, **p = 0.1397, q = 0.1834**), credit-card payment (p = 0.4463, q = 0.5515), `gender_Male` (p = 0.7363, q = 0.8590), mailed check (p = 0.9629, q = 0.9976), `Partner_Yes` (p = 0.9901, q = 0.9976) and `DeviceProtection_Yes` (p = 0.9980, q = 0.9976). None is significant at raw p < 0.05.

**`OnlineBackup` — not significant on the real data:** the old synthetic run flagged this coefficient as borderline significant. In the refitted real-data model it is **p = 0.1397 (q = 0.1834)**, so the claim does not replicate and it is not significant even before correction.

Full outputs: [`reports/logistic_regression_summary.txt`](reports/logistic_regression_summary.txt), [`reports/logistic_regression_odds_ratios.csv`](reports/logistic_regression_odds_ratios.csv) (coefficient, standard error, z, p, odds ratio, q-value, significance flags), and [`reports/vif_multicollinearity.csv`](reports/vif_multicollinearity.csv) (all before/after/sensitivity VIFs).

---

## 💵 Cost angle — sizing contract migration

The contract gap is the most actionable association, so here is a deliberately simple dollar size. For each annual contract we take the **observed average tenure gap versus month-to-month** as the illustrative "expected months saved", multiply by the **target contract's average monthly charge**, and scale to a **20% migration scenario (775 of 3,875 month-to-month customers)** and to the full month-to-month pool.

Contract-level observed averages:

| Contract | Customers | Churn rate | Avg monthly charge | Avg tenure (months) | Median tenure (months) |
|---|---:|---:|---:|---:|---:|
| Month-to-month | 3,875 | 42.7% | $66.40 | 18.0 | 12.0 |
| One year | 1,473 | 11.3% | $65.05 | 42.0 | 44.0 |
| Two year | 1,695 | 2.8% | $60.77 | 56.7 | 64.0 |

**Contract-migration sizing table:**

| Move | Target churn rate | Avg monthly charge | Expected months saved | Value per migrated customer | 20% scenario (775 customers) | Full month-to-month pool (3,875 customers) |
|---|---:|---:|---:|---:|---:|---:|
| Month-to-month → One year | 11.3% | $65.05 | +24.0 months | **$1,561.70** | **$1,210,316** | **$6,051,578** |
| Month-to-month → Two year | 2.8% | $60.77 | +38.7 months | **$2,351.72** | **$1,822,584** | **$9,112,920** |

**How to read it:** using the unrounded contract averages (displayed rounded above), moving one customer from month-to-month to a one-year contract is sized at about **$65.05 × 24.0 months ≈ $1,561.70** of illustrative lifetime revenue; a two-year contract at about **$60.77 × 38.7 months ≈ $2,351.72**. A 20% migration (775 customers) is therefore worth roughly **$1.21M** (one-year) or **$1.82M** (two-year), and the full month-to-month pool roughly **$6.05M / $9.11M**.

**What this is not:** planning arithmetic, not a causal forecast. Annual-contract customers already stay longer for many reasons (selection), so the observed tenure gap overstates what a migration offer would achieve. The calculation uses each target contract's average monthly charge (already lower than month-to-month's $66.40, so a typical discount is reflected), assumes that charge holds for the whole tenure gap, and **excludes margin, incentive cost and campaign cost**. Test it with a randomised pilot with a holdout, not a rollout. Full table: [`reports/contract_migration_cost.csv`](reports/contract_migration_cost.csv).

---

## ✅ Recommendations — hypotheses to test, not proven effects

These are **candidate hypotheses** derived from observed associations. None has been tested causally, and no impact percentage should be treated as a forecast.

| Priority | Hypothesis / action | Evidence from this analysis | How to test it |
|---|---|---|---|
| 1 | Test migration offers from month-to-month to annual contracts | 42.7% vs 6.8% pooled annual churn (V = 0.41); model OR 0.258 (two-year) and 0.513 (one-year); illustrative 20% migration value **$1,210,316** (one-year) or **$1,822,584** (two-year) | Randomised pilot: offer to a random subset of month-to-month customers with a holdout; compare churn and net revenue after 12–24 months; include incentive cost and margin |
| 2 | Investigate the fiber-optic experience (support, installation, pricing) | 41.9% vs 19.0% DSL (V = 0.32); VIF-cleaned model OR **2.465** (p < 0.0001, q < 0.0001); Fiber VIF **2.01**, maximum VIF **2.79** | Survey + support-ticket analysis; compare fiber cohorts; pilot support/installation improvements |
| 3 | Strengthen first-year onboarding | 47.4% churn at 0–12 months vs 9.5% at 49–72 months; median tenure 10 vs 38 months | Pilot onboarding journey on new customers; measure 90-day and 12-month churn vs control |
| 4 | Include senior citizens in retention outreach | 41.7% vs 23.6% churn; model OR 1.241 (p = 0.0110, q = 0.0165); raw V = 0.150 (small) | Test assisted/phone support offer on a randomised segment |
| 5 | Do **not** treat the raw price gap as an independent price effect | Churned customers pay $13.18 more per month (d = 0.446), but `MonthlyCharges` is collinear with internet/service flags (VIF 862.66) and excluded from the final model | Test targeted discounts only in a randomised pilot with a holdout; collect data that separates price from plan configuration |
| 6 | Use the model for prioritisation, not automatic decisions | Holdout AUC 0.839, 5-fold CV AUC 0.843 ± 0.008; top 20% captures 50.0% of churners; the 0.5 threshold recall is only 0.527 | Recalibrate on a newer cohort; choose thresholds from retention capacity and cost, not 0.5 |

**Illustrative churn arithmetic (not a forecast):** if 20% of month-to-month customers (775) moved to annual contracts and then churned at the pooled annual rate (6.8%) instead of the month-to-month rate (42.7%), that would be about **279 fewer churners** in this sample and overall churn would fall from 26.5% to roughly **22.6%** (−4.0 percentage points). This assumes the annual-contract churn rate applies causally to switchers, which the data cannot verify — selection effects are likely. It is hypothesis sizing only.

---

## 🧾 Data source & cleaning

### Real IBM Telco Customer Churn dataset

- **File:** `data/raw/telco_customer_churn.csv` — **7,043 rows × 21 columns**; `data/processed/telco_customer_churn_cleaned.csv` — **7,043 rows × 22 columns** (the extra column is `Churn_binary`), regenerated by the notebook.
- **Origin:** IBM's public Telco Customer Churn sample ([`Telco-Customer-Churn.csv`](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)), also mirrored on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) as `WA_Fn-UseC_-Telco-Customer-Churn.csv` (`blastchar/telco-customer-churn`). Public benchmark data, not collected by the author.
- **Raw-file profile:** 1,869 churners (**26.54%**; 26.5%), 5,174 retained; **0 duplicate rows**, **0 duplicate customerIDs**, **0 negative tenure**, **0 implausible `MonthlyCharges`** (range $18.25–$118.75), canonical category labels only, and **no `Unknown` contracts**.
- **The one real cleaning issue — 11 blank `TotalCharges`:** the raw file stores `TotalCharges` as text and has **11 blank (whitespace-only) values**, all for customers with `tenure = 0`. Cleaning fills them as `tenure × MonthlyCharges = $0.00`. The raw file has **0** parsed zero `TotalCharges`; the cleaned file has **11 zero totals**, all from those blank new-customer rows. No rows are dropped.
- **Cleaned-file validation:** 0 missing values, 0 duplicate customerIDs, tenure 0–72 months (mean 32.4), `MonthlyCharges` $18.25–$118.75 (mean $64.76, median $70.35), `TotalCharges` $0.00–$8,684.80 (mean $2,279.73).

### Synthetic messy fixture (cleaning tests only)

- **File:** `data/raw/telco_customer_churn_synthetic.csv` — **1,015 rows** × 21 columns; kept **only** to unit-test the cleaning rules in `tests/test_cleaning.py`. It is **not** used for any finding, chart, test statistic or model in this README.
- **What it contains:** 15 exact duplicate rows (all duplicated `customerID`s) → **1,000** unique customers; category-casing variants (18 `month-to-month`, 20 `ELECTRONIC CHECK`); missing `Contract` (20), `OnlineSecurity` (20), `TechSupport` (20) and `TotalCharges` (30); 3 negative tenures (−5); 4 sentinel `MonthlyCharges` of 0.01 and 1 of 999.99; `TotalCharges` stored as text with whitespace and blanks.
- **Zero-`TotalCharges` discrepancy resolved:** the old README said 73 zero `TotalCharges` while the raw synthetic file has **74**. Both are correct at different stages: **74 zeros** in the raw file → **73 after** exact deduplication (one zero row, `7284-216`, is one of the duplicated pairs). On the **real** IBM file the corresponding counts are **0** zeros raw → **11** zero totals after filling the 11 blanks (all tenure = 0). The notebook and tests report the stage next to every count (`reports/key_metrics.json` records `zero_total_charges_raw = 74` and `zero_total_charges_after_dedupe = 73` for the fixture).

### Cleaning rules (all in `src/cleaning.py`, one test each)

Every change is recorded in [`reports/cleaning_log.txt`](reports/cleaning_log.txt) and enforced by `validate_clean_data()` (no missing values, unique IDs, `tenure ≥ 0`, `MonthlyCharges` in [10, 200], consistent `Churn`/`Churn_binary`, canonical categories only).

| Rule | Real IBM file | Synthetic fixture (test only) |
|---|---|---|
| Canonicalize category labels (`standardize_categoricals`) | 0 changes | Normalizes 18 Contract + 20 PaymentMethod labels; acronyms (`DSL`) preserved |
| Parse `TotalCharges` text, blanks → missing (`clean_total_charges`) | Strips whitespace from 11 values; 11 empty fields → missing | Strips whitespace; blanks → missing |
| Repair negative tenure from billing ratio, else drop (`fix_tenure`) | 0 rows | 3 negative tenures repaired via `round(TotalCharges / MonthlyCharges)` (not `abs()`) |
| Repair implausible `MonthlyCharges` from billing ratio or segment median (`repair_monthly_charges`) | 0 rows | 5 sentinel/typo values repaired (not IQR-capped) |
| Remove exact duplicates, then duplicate `customerID` (keep first) (`remove_duplicates`) | 0 removed | 15 exact duplicates removed → 1,000 unique |
| Fill missing values by documented rule (`handle_missing_values`) | Fills 11 `TotalCharges` with `tenure × MonthlyCharges` (= $0.00) | `Contract` → `Unknown`; services conditional on `InternetService`; `TotalCharges` → `tenure × MonthlyCharges` |
| Cast dtypes and create `Churn_binary` (`fix_data_types`) | 7,043 rows | 1,000 rows |
| Validate invariants (`validate_clean_data`) | Passes | Passes |

---

## 📖 Data dictionary

| Column | Type | Description / allowed values |
|---|---|---|
| `customerID` | string | Unique customer identifier (real IBM format, e.g. `7590-VHVEG`) |
| `gender` | category | `Female`, `Male` |
| `SeniorCitizen` | int (0/1) | 1 if senior citizen, else 0 |
| `Partner` | category | `Yes`, `No` — lives with a partner |
| `Dependents` | category | `Yes`, `No` — has dependents |
| `tenure` | int | Months with the company (cleaned range 0–72; 0 for new customers) |
| `PhoneService` | category | `Yes`, `No` |
| `MultipleLines` | category | `Yes`, `No`, `No phone service` |
| `InternetService` | category | `DSL`, `Fiber optic`, `No` |
| `OnlineSecurity` | category | `Yes`, `No`, `No internet service` |
| `OnlineBackup` | category | `Yes`, `No`, `No internet service` |
| `DeviceProtection` | category | `Yes`, `No`, `No internet service` |
| `TechSupport` | category | `Yes`, `No`, `No internet service` |
| `StreamingTV` | category | `Yes`, `No`, `No internet service` |
| `StreamingMovies` | category | `Yes`, `No`, `No internet service` |
| `Contract` | category | `Month-to-month`, `One year`, `Two year` (real data); `Unknown` appears only in the synthetic fixture when the source is missing |
| `PaperlessBilling` | category | `Yes`, `No` |
| `PaymentMethod` | category | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` |
| `MonthlyCharges` | float | Monthly bill in USD (cleaned range $18.25–$118.75) |
| `TotalCharges` | float | Cumulative billed amount in USD (numeric after cleaning; missing filled as `tenure × MonthlyCharges`) |
| `Churn` | category | `Yes`, `No` — target |
| `Churn_binary` | int (0/1) | `1` if `Churn == Yes`, else `0` (created for modeling) |

---

## 🔬 Method (notebook walkthrough)

The notebook (`notebooks/01_customer_churn_analysis.ipynb`) is fully executed with visible outputs and covers:

1. **Data quality & cleaning** — raw inspection on the real file, the 11 blank `TotalCharges` fix, and the synthetic fixture's 74 → 73 zero-count reconciliation; cleaning log and hard validation assertions
2. **Exploratory analysis** — 6 charts, each followed by a takeaway written from that chart's printed numbers
3. **Feature creation** — tenure groups, service count (used to actually test the "more services" claim), above-median charge flag
4. **Statistical tests** — chi-square, Welch t-test, Mann–Whitney U, Spearman correlation, with effect sizes and Benjamini–Hochberg q-values
5. **Logistic regression** — VIF diagnostic on the 22-predictor candidate, `MonthlyCharges` dropped for severe multicollinearity, refitted 21-predictor final model, explicit design matrix with `assert` on expected columns, `TotalCharges` also excluded, stratified 80/20 holdout and 5-fold stratified cross-validated AUC, ROC curve, confusion matrix and top-of-ranking capture metrics
6. **Cost angle** — contract-migration sizing from average monthly charge × observed tenure gap
7. **Findings, recommendations (as hypotheses) and limitations**

### ⚠️ Limitations

- **Observational and cross-sectional:** all results are associations, not causal effects. Contract migration and onboarding recommendations must be tested in randomised pilots. Satisfaction, usage, competitor offers, discounts, service quality, acquisition channel and region are not in the dataset; and there is no time dimension (no trends, seasonality or churn timing).
- **Selection effects in the cost table:** annual-contract customers differ from month-to-month customers in many ways; the observed 42.0 vs 18.0 month (one-year) and 56.7 vs 18.0 month (two-year) tenure gaps are not causal estimates. The table also ignores margin, incentive cost and campaign cost, and assumes the target contract's average monthly charge applies for the whole tenure gap.
- **Statistical significance vs practical importance:** n = 7,043 makes small effects significant (e.g., service-count ρ = −0.06). Effect sizes are reported alongside every test. Benjamini–Hochberg correction is applied within two families: the 6 statistical tests (all 6 survive, all q < 0.0001) and the 21 model coefficients (**14 survive**). After removing collinear `MonthlyCharges`, Fiber optic survives clearly (OR 2.465, q < 0.0001) and `InternetService_No` also survives (OR 0.448, q < 0.0001). `OnlineBackup` is not significant on the real data (p = 0.1397), unlike the previous synthetic run.
- **Model limits:** pseudo R² = 0.282; holdout AUC 0.839, 5-fold CV AUC 0.843 ± 0.008. No interactions, non-linear terms, calibration or cost-based threshold tuning; the default 0.5 threshold misses about 47% of churners (recall 0.527). `TotalCharges` is excluded because it is collinear with `tenure × MonthlyCharges` (r = 0.9996). `MonthlyCharges` is excluded from the main model because its candidate-model VIF is **862.66**; after dropping it, the maximum VIF is **2.79**. A sensitivity model that drops the eight service flags instead keeps `MonthlyCharges` at maximum VIF **7.85** and still gives Fiber optic OR **2.379** (BH q < 0.0001). `Contract_Unknown` is included only for data with `Unknown` contracts (synthetic tests); the real file has none, so the real model has 21 predictors. Because `MonthlyCharges` is omitted, the model does not estimate an independent price effect and cannot support a causal price conclusion.
- **Cleaning assumptions:** 11 blank `TotalCharges` values (all tenure = 0) are filled as `tenure × MonthlyCharges = $0`; the 11 resulting zero totals are kept. No rows are dropped from the real dataset. The synthetic messy fixture supports tests of the other cleaning rules but is not used for findings.
- **Dataset scope:** one public telecom dataset; results describe this dataset only and are not a benchmark for all telecom markets.

### Suggested next steps

1. Run a randomised contract-migration pilot with a holdout, pre-registering churn over 12–24 months and incremental net revenue net of incentives and margin.
2. Collect service-quality, satisfaction and support-usage features to investigate the fiber-optic association.
3. Evaluate the model on a newer cohort, add calibration and cost-based thresholds, and compare against regularised regression / gradient boosting. Use it to prioritise retention outreach, never as an automatic churn verdict.

---

## 📁 Repository structure

```
Telco-churn-Analysis/
│
├── data/
│   ├── raw/
│   │   ├── telco_customer_churn.csv              # Real IBM Telco dataset (7,043 rows × 21 cols)
│   │   └── telco_customer_churn_synthetic.csv    # Synthetic messy fixture (1,015 rows; cleaning tests only)
│   └── processed/
│       └── telco_customer_churn_cleaned.csv      # Cleaned real dataset (7,043 rows × 22 cols)
│
├── notebooks/
│   └── 01_customer_churn_analysis.ipynb          # Main analysis notebook (narrative + code + outputs)
│
├── scripts/
│   └── sync_notebook_metrics.py                  # Render notebook markdown percentages from reports/key_metrics.json
│
├── src/
│   ├── cleaning.py                               # Reusable cleaning + validation module
│   ├── analysis.py                               # Statistical helpers: BH correction, ROC AUC, stratified splits, capture
│   ├── modeling.py                               # Auditable design matrix, VIF diagnostic, logit fit, holdout + 5-fold CV
│   └── notebook_text.py                          # Markdown templates + formatter for notebook metric percentages
│
├── tests/
│   ├── conftest.py
│   ├── test_cleaning.py                          # One+ test per cleaning rule, synthetic + real invariants
│   ├── test_analysis.py                          # BH vs statsmodels, ROC AUC, effect labels, CV splits
│   ├── test_modeling.py                          # Design-matrix asserts, real 21 / synthetic 22 columns, VIF diagnostic, AUC/CV
│   ├── test_readme_metrics.py                    # README numbers/figures must match reports/key_metrics.json
│   └── test_notebook_metrics.py                  # Notebook markdown percentages must match reports/key_metrics.json
│
├── reports/
│   ├── cleaning_log.txt                          # Full audit trail of cleaning changes
│   ├── statistical_tests.csv                     # Test statistics, raw p, BH q, effect sizes
│   ├── logistic_regression_summary.txt           # Model statistics output
│   ├── logistic_regression_odds_ratios.csv       # Coefficients, p, odds ratios, BH q-values
│   ├── vif_multicollinearity.csv                 # VIFs: before, after dropping MonthlyCharges, and service-flag sensitivity
│   ├── contract_migration_cost.csv               # Contract-migration dollar sizing table
│   ├── key_metrics.json                          # Single source of truth for README numbers
│   └── figures/                                  # 7 charts, neutral real-data names
│       ├── 01_overall_churn_rate.png
│       ├── 02_churn_by_contract.png
│       ├── 03_churn_by_internet_service.png
│       ├── 04_tenure_by_churn.png
│       ├── 05_monthly_charges_by_churn.png
│       ├── 06_numeric_correlations.png
│       └── 07_model_roc_curve.png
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
git clone https://github.com/alirezz2030/Telco-churn-Analysis.git
cd Telco-churn-Analysis
python -m pip install -r requirements.txt

# Execute the notebook end-to-end (regenerates cleaned CSV, log, reports, key_metrics.json and charts)
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_customer_churn_analysis.ipynb

# Run the full test suite
python -m pytest -q
```

Tested with **Python 3.14.7**; `requirements.txt` pins exact package versions.

### Option B — run in Google Colab (no local install)

Click the **Open in Colab** badge at the top, then run the first setup cell. In Colab it runs `!git clone --depth 1 https://github.com/alirezz2030/Telco-churn-Analysis.git` into `/content/Telco-churn-Analysis` when the folder is absent and changes into it; the following setup cell detects Colab, imports `src/` and `data/`, and adds the project root to `sys.path`. The clone cell is a no-op in a local checkout.

---

## 📊 All charts

| Chart | Message |
|---|---|
| `01_overall_churn_rate.png` | Overall churn rate is 26.5% (1,869 of 7,043) on the real IBM Telco data |
| `02_churn_by_contract.png` | Month-to-month churn (42.7%) is 6.3× pooled annual-contract churn (6.8%) |
| `03_churn_by_internet_service.png` | Fiber optic customers churn at 41.9% — the highest of the three internet groups |
| `04_tenure_by_churn.png` | Churned customers leave earlier: median tenure 10 vs 38 months |
| `05_monthly_charges_by_churn.png` | Churned customers pay $13.18 more per month on average (d = 0.446) |
| `06_numeric_correlations.png` | Tenure has the strongest numeric correlation with churn (r = −0.352) |
| `07_model_roc_curve.png` | Holdout ROC AUC 0.839; 5-fold CV AUC 0.843 ± 0.008 |

---

## 🔁 Reproducibility

- **One source of truth:** the notebook exports all headline numbers to [`reports/key_metrics.json`](reports/key_metrics.json). Every figure quoted in this README is copied from that file, and [`tests/test_readme_metrics.py`](tests/test_readme_metrics.py) fails if the README drifts from it, references a stale figure, or uses the old repository-link capitalization. The percentage-bearing notebook markdown cells are also rendered from `key_metrics.json` by [`scripts/sync_notebook_metrics.py`](scripts/sync_notebook_metrics.py), and [`tests/test_notebook_metrics.py`](tests/test_notebook_metrics.py) fails if they drift.
- **Deterministic splits:** the 80/20 holdout and the 5-fold CV use fixed seeds (`seed = 42`) and stratified sampling implemented in `src/analysis.py` (no scikit-learn dependency needed).
- **Multiple-testing correction:** Benjamini–Hochberg is implemented in `src/analysis.py` and cross-checked against `statsmodels.stats.multitest.multipletests(method="fdr_bh")` in `tests/test_analysis.py`.
- **Test suite:** 44 tests cover every cleaning rule, the real and synthetic data invariants, statistical helpers, model design-matrix and VIF assertions, holdout/CV metrics, and README/notebook↔JSON consistency.

---

## 👤 Author

**Alireza ("Ali Rezz")** — Data Analyst / Python & Django Developer

- GitHub: [github.com/alirezz2030](https://github.com/alirezz2030)
- LinkedIn: [linkedin.com/in/narimannamjo](https://www.linkedin.com/in/narimannamjo) — the same profile linked from the GitHub account

---

## 📄 License

This project is open-source and available under the **MIT License** — see [`LICENSE`](LICENSE).

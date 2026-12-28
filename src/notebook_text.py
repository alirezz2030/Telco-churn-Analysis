"""Markdown narrative for the Telco notebook, rendered from key_metrics.json.

Every percentage-bearing markdown cell in `notebooks/01_customer_churn_analysis.ipynb`
is generated from `reports/key_metrics.json` using the templates below. Run
`python scripts/sync_notebook_metrics.py` after the metrics file changes; the test
`tests/test_notebook_metrics.py` fails if the notebook markdown drifts.
"""
from __future__ import annotations

import re
from typing import Any

TOKEN_RE = re.compile(r"\{\{([a-z0-9_]+)\}\}")


def metric_values(metrics: dict[str, Any]) -> dict[str, str]:
    """Format all notebook markdown values from the exported key metrics."""
    ds = metrics["dataset"]
    eda = metrics["eda"]
    model = metrics["model"]
    cost = metrics["cost"]
    contract = eda["contract"]
    internet = eda["internet"]
    tenure_groups = eda["tenure_groups"]
    service_count = eda["service_count"]
    high_charges = eda["high_charges"]
    senior = eda["senior_citizen"]
    coefs = {c["feature"]: c for c in model["coefficients"]}
    tenure_odds_ratio = float(coefs["tenure"]["odds_ratio"])
    recall_pct = float(model["recall"]) * 100.0
    top10 = model["top10"]
    top20 = model["top20"]
    n_test = int(model["n_test"])
    scenario_share = float(cost["scenario_share_pct"])
    scenario_customers = int(cost["scenario_customers"])
    m2m_rate = float(contract["Month-to-month"]["churn_rate_pct"])
    annual_rate = float(eda["pooled_annual"]["churn_rate_pct"])
    fewer_churners = scenario_customers * (m2m_rate - annual_rate) / 100.0
    illustrative_churn = (
        (float(ds["churned"]) - fewer_churners) / float(ds["clean_rows"]) * 100.0
    )

    def pct(value: float, digits: int = 1) -> str:
        return f"{float(value):.{digits}f}%"

    return {
        "churn_rate": pct(ds["churn_rate_pct"]),
        "m2m_churn": pct(contract["Month-to-month"]["churn_rate_pct"]),
        "one_year_churn": pct(contract["One year"]["churn_rate_pct"]),
        "two_year_churn": pct(contract["Two year"]["churn_rate_pct"]),
        "pooled_annual_churn": pct(eda["pooled_annual"]["churn_rate_pct"]),
        "fiber_churn": pct(internet["Fiber optic"]["churn_rate_pct"]),
        "dsl_churn": pct(internet["DSL"]["churn_rate_pct"]),
        "no_internet_churn": pct(internet["No"]["churn_rate_pct"]),
        "tenure_0_12_churn": pct(tenure_groups["0-12 months"]["churn_rate_pct"]),
        "tenure_13_24_churn": pct(tenure_groups["13-24 months"]["churn_rate_pct"]),
        "tenure_25_48_churn": pct(tenure_groups["25-48 months"]["churn_rate_pct"]),
        "tenure_49_72_churn": pct(tenure_groups["49-72 months"]["churn_rate_pct"]),
        "svc_0_churn": pct(service_count["0"]["churn_rate_pct"]),
        "svc_1_churn": pct(service_count["1"]["churn_rate_pct"]),
        "svc_2_churn": pct(service_count["2"]["churn_rate_pct"]),
        "svc_3_churn": pct(service_count["3"]["churn_rate_pct"]),
        "svc_4_churn": pct(service_count["4"]["churn_rate_pct"]),
        "svc_5_churn": pct(service_count["5"]["churn_rate_pct"]),
        "svc_6_churn": pct(service_count["6"]["churn_rate_pct"]),
        "high_charges_above_churn": pct(high_charges["above_median"]["churn_rate_pct"]),
        "high_charges_below_churn": pct(high_charges["below_or_equal_median"]["churn_rate_pct"]),
        "senior_churn": pct(senior["1"]["churn_rate_pct"]),
        "non_senior_churn": pct(senior["0"]["churn_rate_pct"]),
        "charges_diff_pct": pct(eda["charges_mean_diff_pct"]),
        "accuracy_pct": pct(model["accuracy_pct"]),
        "baseline_pct": pct(model["baseline_pct"]),
        "top20_capture_pct": pct(top20["capture_pct"]),
        "top20_precision_pct": pct(top20["precision_pct"]),
        "top10_capture_pct": pct(top10["capture_pct"]),
        "top10_precision_pct": pct(top10["precision_pct"]),
        "top10_share": f"{float(top10['n_targeted']) / n_test * 100.0:.0f}%",
        "top20_share": f"{float(top20['n_targeted']) / n_test * 100.0:.0f}%",
        "holdout_share": f"{float(n_test) / float(ds['clean_rows']) * 100.0:.0f}%",
        "recall_pct": f"{recall_pct:.1f}%",
        "missed_pct": f"{100.0 - recall_pct:.0f}%",
        "auc_pct": f"{round(float(model['test_auc']) * 100):d}%",
        "tenure_drop_pct": f"{(1.0 - tenure_odds_ratio) * 100.0:.1f}%",
        "scenario_share": f"{scenario_share:g}%",
        "illustrative_churn_pct": pct(illustrative_churn),
        "illustrative_fewer": f"{round(fewer_churners)}",
        "illustrative_drop_pp": f"{float(ds['churn_rate_pct']) - illustrative_churn:.1f}",
    }


def render_template(template: str, values: dict[str, str]) -> str:
    """Replace ``{{token}}`` placeholders with metric-derived strings."""
    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        try:
            return values[key]
        except KeyError as exc:
            raise KeyError(f"Unknown notebook metric token: {key}") from exc

    return TOKEN_RE.sub(replace, template)


def render_cell(cell_id: str, metrics: dict[str, Any]) -> str:
    return render_template(TEMPLATES[cell_id], metric_values(metrics))


TEMPLATES: dict[str, str] = {
    "78db8582": r"""# 📉 Telco Customer Churn Analysis

## End-to-End Data Analysis Portfolio Project

**Business Question:** Which customer characteristics are associated with churn in the IBM Telco Customer Churn dataset, and where should a retention team focus?

This notebook walks through a complete analysis workflow on the **real IBM Telco Customer Churn dataset** (7,043 customers, {{churn_rate}} churn): cleaning and validation, exploratory analysis, statistical tests with Benjamini–Hochberg correction, a logistic regression with holdout and cross-validated AUC, and a cost-angle table for contract migration.

> **Data provenance — read this first.** The analysis uses the public **IBM Telco Customer Churn** dataset (7,043 customers × 21 columns; 1,869 churners = {{churn_rate}}), distributed by IBM as [`Telco-Customer-Churn.csv`](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) and mirrored on Kaggle as [`WA_Fn-UseC_-Telco-Customer-Churn.csv`](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (`blastchar/telco-customer-churn`). It is a real, widely used public dataset, not data collected by the author. The raw file has no duplicate rows and no injected errors: the only cleaning needed is **11 blank `TotalCharges` values** (all for customers with `tenure = 0`), filled as `tenure × MonthlyCharges = 0`.
>
> **Synthetic file — tests only.** The earlier synthetic messy sample (1,015 rows) is kept only as `data/raw/telco_customer_churn_synthetic.csv` so the cleaning rules can be unit-tested. It is never used for analysis or findings in this notebook.

### Who is this for?
This notebook is written so a non-technical reader can follow the **markdown text and charts** and skip the code. All code is separated and commented for reproducibility.

### What's inside
1. **Data quality & cleaning** — every change logged, with hard validation checks
2. **Exploratory data analysis** — 6 charts, each followed by a takeaway written from its output
3. **Feature creation** — tenure groups, service count, charge flag
4. **Statistical tests** — chi-square, Welch t-test, Mann–Whitney U, Spearman correlation, with effect sizes and Benjamini–Hochberg correction
5. **Logistic regression** — VIF diagnostic, MonthlyCharges removed for severe collinearity, 21-predictor refit, holdout test, 5-fold cross-validated AUC, ROC curve and benchmark table
6. **Cost angle** — contract-migration dollar sizing from average monthly charge × observed tenure gap
7. **Findings, recommendations (labelled as hypotheses) and limitations**

### Dataset at a glance
- **Source:** public IBM Telco Customer Churn dataset ([IBM raw file](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv); [Kaggle mirror](https://www.kaggle.com/datasets/blastchar/telco-customer-churn))
- **Raw file:** `data/raw/telco_customer_churn.csv` — 7,043 rows × 21 columns
- **Cleaned file:** `data/processed/telco_customer_churn_cleaned.csv` — 7,043 rows × 22 columns
- **Target:** `Churn` (Yes/No), encoded as `Churn_binary` (1/0) for modeling — 1,869 churners ({{churn_rate}})
- **Synthetic fixture (unit tests only):** `data/raw/telco_customer_churn_synthetic.csv` — 1,015 rows""",
    "3071e797": r"""### Cleaned-data validation ✅

The real cleaned file passes every hard check:

- **7,043 rows × 22 columns**, **0 missing values**, **0 duplicate customerIDs**
- `tenure` 0–72 months (mean **32.4**)
- `MonthlyCharges` **$18.25–$118.75** (mean **$64.76**, median **$70.35**)
- `TotalCharges` **$0.00–$8,684.80** (mean **$2,279.73**); the **11 zero totals** are the 11 blank `TotalCharges` rows, all with `tenure = 0`, filled as `tenure × MonthlyCharges`
- Categories are canonical only: `Contract` ∈ {Month-to-month, One year, Two year} (no `Unknown`), `InternetService` ∈ {DSL, Fiber optic, No}
- `Churn` distribution: No **5,174** / Yes **1,869** → churn rate **{{churn_rate}}**

The data is now ready for analysis.""",
    "2221b641": r"""### Finding 1 — {{churn_rate}} of customers in this dataset churned

**1,869 of 7,043 customers ({{churn_rate}})** churned; **5,174** stayed. That matches the well-known ~{{churn_rate}} churn rate of the IBM Telco dataset.""",
    "89e797f7": r"""### Finding 2 — Month-to-month customers churn at {{m2m_churn}}, about 6.3× the pooled annual-contract rate

Month-to-month customers churn at **{{m2m_churn}}** (1,655 of 3,875), compared with **{{one_year_churn}}** for one-year (166 of 1,473) and **{{two_year_churn}}** for two-year contracts (48 of 1,695). Pooled annual-contract churn is **{{pooled_annual_churn}}** (214 of 3,168), so month-to-month churn is **6.3×** higher. Cramér's V = **0.41 (moderate, see Section 4)**.

Contract has the strongest categorical association in this dataset, but that is an **association, not a causal effect**: customers who choose annual contracts also differ in tenure, services, payment method and other ways. The size of the gap in dollar terms is estimated later.""",
    "98d51413": r"""### Finding 3 — Fiber optic customers churn at {{fiber_churn}}, the highest internet group

Fiber optic customers churn at **{{fiber_churn}}** (1,297 of 3,096), versus **{{dsl_churn}}** for DSL (459 of 2,421) and **{{no_internet_churn}}** for customers with no internet service (113 of 1,526). Cramér's V = **0.32 (moderate, see Section 4)**.

The **possible explanations** — price, service quality, installation experience, contract mix, or the types of customers who choose fiber — cannot be separated with this dataset because it contains no satisfaction, usage, support-ticket or cost-to-serve fields. They remain hypotheses for follow-up, not conclusions.""",
    "ae524547": r"""### Finding 4 — Churned customers have much shorter tenure: median 10 vs 38 months

Churned customers have a mean tenure of **18.0 months** versus **37.6 months** for retained customers (about **2.1×** on the mean), and a median of **10 vs 38 months** (about **3.8×**). The histogram shows churn is concentrated early: **{{tenure_0_12_churn}}** of customers with 0–12 months of tenure churned (1,037 of 2,186), versus **{{tenure_13_24_churn}}** (13–24 months), **{{tenure_25_48_churn}}** (25–48 months) and **{{tenure_49_72_churn}}** (49–72 months). Mann–Whitney U = 2,515,538, rank-biserial = **−0.48** (see Section 4).

Early tenure is a strong signal, not proof that onboarding *causes* retention to improve.""",
    "e5e19917": r"""### Finding 5 — Churned customers pay $13.18 more per month, but price is entangled with plan mix

Churned customers pay **$74.44/month** on average versus **$61.27** for retained customers — a difference of **$13.18** ({{charges_diff_pct}} higher), with Cohen's d = **0.45** (small-to-moderate). Medians are **$79.65 vs $64.43**, and the distributions overlap heavily.

Higher monthly charges are associated with churn in this raw comparison, but this is observational data: it does **not** show that price pushes customers away. In the IBM Telco data, `MonthlyCharges` is almost a deterministic function of internet type and the subscribed add-on services. The 22-predictor candidate model therefore gives it a VIF of **862.66** (Section 5), so `MonthlyCharges` is dropped from the regression. The model does **not** estimate an independent price effect; the raw gap remains descriptive.
""",
    "48756d68": r"""### Feature notes — churn is concentrated early; service count is not a clean loyalty ladder

- **Tenure:** churn falls from **{{tenure_0_12_churn}}** in the 0–12 month group to **{{tenure_13_24_churn}}** at 13–24 months, **{{tenure_25_48_churn}}** at 25–48 months and **{{tenure_49_72_churn}}** at 49–72 months.
- **Service count (0–6):** churn is **{{svc_0_churn}}** with zero services, jumps to **{{svc_1_churn}}** with one service, then falls to **{{svc_2_churn}}**, **{{svc_3_churn}}**, **{{svc_4_churn}}**, **{{svc_5_churn}}** and **{{svc_6_churn}}** as services rise to six. The pattern is not monotonic: 551 of the 966 one-service customers are fiber-optic-only internet subscribers, so this feature is heavily confounded with plan mix. Spearman ρ = **−0.06** (statistically significant only because n = 7,043, and practically negligible). "More services = more loyalty" is not a clean causal story.
- **Monthly charges:** customers paying above the median (**$70.35**) churn at **{{high_charges_above_churn}}** vs **{{high_charges_below_churn}}** below the median — a raw gap that reflects plan/service mix. `MonthlyCharges` is kept for descriptive EDA but excluded from the regression because of severe collinearity with those plan flags (Section 5).
""",
    "c5e8ed2c": r"""### Statistical findings — significant, but mostly small-to-moderate effects

| Test | Comparison | Statistic | p-value | BH q-value | Effect size | Label |
|---|---|---|---|---|---|---|
| Chi-square | Contract type vs churn (n=7,043) | χ²(2) = 1,184.60 | <0.0001 | <0.0001 | Cramér's V = 0.410 | Moderate |
| Chi-square | Internet service vs churn (n=7,043) | χ²(2) = 732.31 | <0.0001 | <0.0001 | Cramér's V = 0.322 | Moderate |
| Welch t-test | MonthlyCharges: churned vs retained | t = 18.41 | <0.0001 | <0.0001 | Cohen's d = 0.446 | Small |
| Mann–Whitney U | Tenure: churned vs retained | U = 2,515,538 | <0.0001 | <0.0001 | Rank-biserial = −0.480 | Small |
| Chi-square | Senior citizen vs churn (n=7,043) | χ²(1) = 159.43 | <0.0001 | <0.0001 | Cramér's V = 0.150 | Small |
| Spearman correlation | Total services (0–6) vs churn | ρ = −0.060 | <0.0001 | <0.0001 | — | Negligible |

**What this means in plain language**
- **Contract type has the strongest categorical association** (V = **0.41, moderate**): month-to-month churn is {{m2m_churn}} vs {{one_year_churn}} (one-year) and {{two_year_churn}} (two-year).
- **Internet service type also matters** (V = **0.32, moderate**): fiber optic {{fiber_churn}} vs DSL {{dsl_churn}} vs none {{no_internet_churn}}.
- **Churned customers have much shorter tenure** (median 10 vs 38 months; rank-biserial = **−0.48, moderate-ish** by magnitude but labelled Small under the documented 0.50 cut-off).
- **Churned customers pay more per month** ($74.44 vs $61.27; d = 0.45, small-to-moderate) — but `MonthlyCharges` is collinear with internet/service flags (VIF 862.66) and excluded from the model, so the model does not isolate an independent price effect.
- **Senior citizens churn more often** ({{senior_churn}} vs {{non_senior_churn}}, V = 0.15 small); the model OR is 1.24 after controls (p = 0.011, q = 0.0165).
- **"More services = more loyalty" is not a clean story:** Spearman ρ = **−0.06** (negligible, though p < 0.0001 because n = 7,043) and the service-count pattern is non-monotonic (1 service {{svc_1_churn}}, 6 services {{svc_6_churn}}; chi-square across the seven groups χ²(6) = 390.94, p < 0.0001, V = 0.236).

**Multiple-testing correction:** the p-values above are adjusted with **Benjamini–Hochberg** within the 6-test family. All six q-values are **< 0.0001** (largest: service-count q = 4.6 × 10⁻⁷), so **all six tests survive** correction. That does not make small effects important: with n = 7,043, significance is cheap; effect sizes are the better guide.

**Caveat:** these are observational associations. The model coefficients in Section 5 are a separate family of 21 tests, corrected separately.""",
    "eca0d0a5": r"""### Regression results — fiber survives after removing collinear MonthlyCharges

The refitted full-sample model (7,043 customers, **21 predictors**) has **Pseudo R² = 0.282**. **14 of 21** predictors are significant at raw p < 0.05, and the same **14 of 21** survive Benjamini–Hochberg correction (**q < 0.05**) within the 21-coefficient family:

| Predictor | Odds ratio | Raw p | BH q | Interpretation (holding the other variables constant) |
|---|---:|---:|---:|---|
| Tenure (per additional month) | 0.966 | <0.0001 | <0.0001 | Lower odds per month (≈ {{tenure_drop_pct}} lower per month) |
| Internet service: Fiber optic (vs DSL) | 2.465 | <0.0001 | <0.0001 | Higher odds; stronger after removing collinear MonthlyCharges |
| Contract: Two year (vs Month-to-month) | 0.258 | <0.0001 | <0.0001 | Much lower odds of churn |
| Contract: One year (vs Month-to-month) | 0.513 | <0.0001 | <0.0001 | Lower odds of churn |
| Internet service: No (vs DSL) | 0.448 | <0.0001 | <0.0001 | Lower odds |
| PaperlessBilling: Yes | 1.402 | <0.0001 | <0.0001 | Higher odds (likely a proxy for customer/plan mix) |
| OnlineSecurity: Yes | 0.696 | <0.0001 | <0.0001 | Lower odds |
| TechSupport: Yes | 0.717 | <0.0001 | 0.0002 | Lower odds |
| PhoneService: Yes | 0.612 | 0.0001 | 0.0003 | Lower odds |
| MultipleLines: Yes | 1.349 | 0.0001 | 0.0003 | Higher odds after controls |
| StreamingMovies: Yes | 1.325 | 0.0004 | 0.0007 | Higher odds |
| StreamingTV: Yes | 1.307 | 0.0008 | 0.0014 | Higher odds |
| PaymentMethod: Electronic check | 1.369 | 0.0009 | 0.0014 | Higher odds |
| SeniorCitizen (1 vs 0) | 1.241 | 0.0110 | 0.0165 | Higher odds |

**What does not survive BH (7 predictors):** Dependents (OR 0.846, p = 0.062, q = 0.087), OnlineBackup (OR 0.893, p = 0.140, q = 0.183), and five predictors with p > 0.44 (credit-card payment, gender, mailed check, Partner, DeviceProtection). `OnlineBackup` is **not** significant (p = 0.140), so the earlier synthetic-run claim does not replicate.

**Why the fiber result changed:** in the 22-predictor candidate with `MonthlyCharges`, Fiber optic had VIF **148.26** and the unstable estimate OR **5.58** (p = 0.032, BH q = 0.089). After dropping `MonthlyCharges`, Fiber optic's VIF falls to **2.01**, its OR is **2.465**, and its p and BH q are both **< 0.0001**. The earlier "fails correction" statement was an artifact of collinearity, not a robust null finding. `InternetService_No` likewise moves from p = 0.046 / q = 0.112 to OR 0.448, p < 0.0001 / q < 0.0001.

**Bottom line:** on the real IBM data, tenure, fiber optic (vs DSL), both annual contract types, no internet, paperless billing, online security, tech support, phone service, multiple lines, streaming TV/movies, electronic check and senior-citizen status are independently associated with churn at q < 0.05. `MonthlyCharges` cannot be interpreted separately because it is collinear with the plan/service bundle. Associations are not causal, and the model is explanatory rather than a production decision engine.
""",
    "8dbc8bc2": r"""### Out-of-sample performance — strong ranking on real data, not a production oracle

On a held-out {{holdout_share}} test set (**1,409 customers**, stratified, seed 42):

| Metric | Value |
|---|---:|
| Train AUC | 0.847 |
| **Holdout test AUC** | **0.839** |
| **5-fold cross-validated AUC** | **0.843 ± 0.008** (folds 0.834–0.854) |
| Accuracy at threshold 0.5 | {{accuracy_pct}} (majority baseline {{baseline_pct}}) |
| True positives / false positives / true negatives / false negatives | 197 / 110 / 925 / 177 |
| Recall / precision at threshold 0.5 | 0.527 / 0.642 |

The single holdout split has 1,409 customers (374 churners), so its AUC is somewhat noisy; the **5-fold cross-validated AUC of 0.843 (SD 0.008)** uses every customer once for validation and sits right next to the holdout **0.839**.

**What does AUC ≈ 0.84 mean for a retention team?** Ranking customers by predicted risk separates churners from stayers well: a randomly chosen churner has about an **{{auc_pct}} chance** of being scored riskier than a randomly chosen stayer. In the holdout, targeting the **top {{top20_share}} by risk (282 customers)** captures **{{top20_capture_pct}} of all churners** (187 of 374) with **{{top20_precision_pct}} precision** and **2.50× lift** over the base rate; the top {{top10_share}} (141 customers) captures **{{top10_capture_pct}}** at **{{top10_precision_pct}} precision** (2.97× lift). That is genuinely useful for prioritising outreach — but the default 0.5 cutoff catches only {{recall_pct}} of churners, and the model estimates risk, not whether an intervention changes behaviour. It is a ranking tool, not an uplift model or an automated churn verdict.
""",
    "32198c30": r"""### Cost angle — what the contract-migration gap is worth

The contract gap is the most actionable finding, so here is a deliberately simple dollar size. For each annual contract we take the **observed average tenure gap versus month-to-month** as the illustrative "expected months saved", multiply by the **target contract's average monthly charge**, and scale to a **{{scenario_share}} migration scenario (775 of 3,875 month-to-month customers)** and to the full month-to-month pool.

Contract-level observed averages:

| Contract | Customers | Churn rate | Avg monthly charge | Avg tenure | Median tenure |
|---|---:|---:|---:|---:|---:|
| Month-to-month | 3,875 | {{m2m_churn}} | $66.40 | 18.0 | 12.0 |
| One year | 1,473 | {{one_year_churn}} | $65.05 | 42.0 | 44.0 |
| Two year | 1,695 | {{two_year_churn}} | $60.77 | 56.7 | 64.0 |""",
    "a72dbca2": r"""**The one table:**

| Move | Target churn rate | Avg monthly charge | Expected months saved | Value per migrated customer | {{scenario_share}} scenario (775 customers) | Full month-to-month pool (3,875) |
|---|---:|---:|---:|---:|---:|---:|
| Month-to-month → One year | {{one_year_churn}} | $65.05 | +24.0 months | **$1,561.70** | **$1,210,316** | **$6,051,578** |
| Month-to-month → Two year | {{two_year_churn}} | $60.77 | +38.7 months | **$2,351.72** | **$1,822,584** | **$9,112,920** |

**How to read it:** using the unrounded contract averages (displayed rounded above), moving one customer from month-to-month to a one-year contract is sized at about **$65.05 × 24.0 months ≈ $1,561.70** of illustrative lifetime revenue; a two-year contract at about **$60.77 × 38.7 months ≈ $2,351.72**. A {{scenario_share}} migration (775 customers) is therefore worth roughly **$1.21M** (one-year) or **$1.82M** (two-year), and the full pool roughly **$6.05M / $9.11M**.

**What this is not:** these are planning arithmetic, not a causal forecast. Annual-contract customers already stay longer for many reasons (selection), so the observed tenure gap overstates what a migration offer would achieve. The calculation uses each target contract's average monthly charge (already lower than month-to-month's $66.40, so a typical discount is reflected), assumes that charge holds for the whole tenure gap, and **excludes margin, incentive cost and campaign cost**. The next step is a randomised pilot with a holdout, not a rollout.""",
    "96928194": r"""## 6. Findings, recommendations and limitations

### What the data shows (real IBM Telco, 7,043 customers)

1. **Overall churn is {{churn_rate}}** (1,869 of 7,043) — the real IBM Telco dataset, not a simulation.
2. **Contract type has the strongest categorical association:** month-to-month churn **{{m2m_churn}}** (1,655/3,875) vs **{{one_year_churn}}** one-year (166/1,473) and **{{two_year_churn}}** two-year (48/1,695); **6.3×** pooled annual churn (**{{pooled_annual_churn}}**); Cramér's V = **0.41 (moderate)**, p and BH q < 0.0001.
3. **Fiber optic customers churn most, and the model signal is strong after fixing collinearity:** **{{fiber_churn}}** (1,297/3,096) vs DSL **{{dsl_churn}}** (459/2,421) and no internet **{{no_internet_churn}}** (113/1,526); V = **0.32 (moderate)**. The 22-predictor candidate with `MonthlyCharges` was severely collinear (MonthlyCharges VIF **862.66**, Fiber VIF **148.26**) and produced a misleading Fiber OR of 5.58 (p = 0.032, q = 0.089). After dropping `MonthlyCharges`, all VIFs are **< 2.8** (Fiber VIF **2.01**) and Fiber OR = **2.465** (p < 0.0001, **q < 0.0001**), which survives BH correction.
4. **Churn is concentrated early:** median tenure **10 months** (churned) vs **38 months** (retained); churn falls from **{{tenure_0_12_churn}}** at 0–12 months to **{{tenure_13_24_churn}}**, **{{tenure_25_48_churn}}** and **{{tenure_49_72_churn}}** in older groups. Rank-biserial = **−0.48** (U = 2,515,538).
5. **Monthly charges differ, but price cannot be separated from plan mix:** $74.44 vs $61.27 (+$13.18, d = 0.45, small). `MonthlyCharges` is nearly deterministic from internet type and add-on flags (VIF **862.66** in the candidate model) and is dropped from the final regression; the raw gap is descriptive, not an independent price effect.
6. **Senior citizens churn more often:** {{senior_churn}} vs {{non_senior_churn}} (V = 0.15, small); refitted model OR 1.241 (p = 0.011, q = 0.0165).
7. **"More services = more loyalty" is not a clean story:** Spearman ρ = −0.06 (negligible) and the service-count pattern is non-monotonic (1 service {{svc_1_churn}}, 6 services {{svc_6_churn}}); service mix is heavily confounded with contract and internet type. In the refitted model, individual services move in different directions: online security and tech support are associated with lower odds, while streaming TV/movies and multiple lines are associated with higher odds.
8. **The model ranks well but is not causal or production-ready:** pseudo R² = **0.282**, holdout AUC **0.839**, 5-fold CV AUC **0.843 ± 0.008**; top {{scenario_share}} by risk captures **{{top20_capture_pct}}** of churners ({{top20_precision_pct}} precision, 2.50× lift). **14 of 21** coefficients survive BH; OnlineBackup (p = 0.140) is not one of them.
9. **The contract gap has a dollar size:** the {{scenario_share}} migration scenario is about **$1.21M** (one-year) or **$1.82M** (two-year) in illustrative lifetime revenue; the full month-to-month pool is about **$6.05M / $9.11M** (arithmetic, not a forecast).
""",
    "bd914101": r"""### Recommendations — hypotheses to test, not proven effects

The actions below are **candidate hypotheses** generated from the associations above. None has been tested causally, and no impact percentage is claimed as fact.

| Priority | Hypothesis / action | Evidence from this analysis | How to test it / dollar size |
|---|---|---|---|
| 1 | Test migration offers from month-to-month to annual contracts | {{m2m_churn}} vs {{pooled_annual_churn}} pooled annual churn (V = 0.41); model OR 0.258 (two-year) and 0.513 (one-year); illustrative {{scenario_share}} migration value ≈ **$1.21M** (one-year) or **$1.82M** (two-year) | Randomised pilot: offer to a random subset of month-to-month customers with a holdout; compare churn and net revenue after 12–24 months; include incentive cost and margin |
| 2 | Investigate the fiber-optic experience (support, installation, pricing) | {{fiber_churn}} vs {{dsl_churn}} DSL (V = 0.32); VIF-cleaned model OR **2.465** (p < 0.0001, q < 0.0001); max VIF after refit 2.79 | Survey + support-ticket analysis; compare fiber cohorts; pilot support/installation improvements |
| 3 | Strengthen first-year onboarding | {{tenure_0_12_churn}} churn at 0–12 months vs {{tenure_49_72_churn}} at 49–72; median tenure 10 vs 38 months | Pilot onboarding journey on new customers; measure 90-day and 12-month churn vs control |
| 4 | Include senior citizens in retention outreach | {{senior_churn}} vs {{non_senior_churn}} churn; model OR 1.241 (p = 0.011, q = 0.0165); raw V = 0.15 (small) | Test assisted/phone support offer on a randomised segment |
| 5 | Do **not** treat the raw price gap as an independent price effect | Churned customers pay $13.18 more/month (d = 0.45), but `MonthlyCharges` is collinear with plan/service flags (VIF 862.66) and excluded from the model | Test targeted discounts only in a randomised pilot with a holdout; collect price/margin data that can separate price from plan configuration |
| 6 | Use the model for prioritisation, not automatic decisions | Holdout AUC 0.839, 5-fold CV 0.843 ± 0.008; top {{scenario_share}} captures {{top20_capture_pct}} of churners; 0.5 threshold recall only 0.527 | Recalibrate on a newer cohort; choose thresholds from retention capacity and cost, not 0.5 |

**Illustrative churn arithmetic (not a forecast):** if {{scenario_share}} of month-to-month customers (775) moved to annual contracts and then churned at the pooled annual rate ({{pooled_annual_churn}}) instead of the month-to-month rate ({{m2m_churn}}), that would be about {{illustrative_fewer}} fewer churners in this sample and overall churn would fall from {{churn_rate}} to roughly {{illustrative_churn_pct}} (−{{illustrative_drop_pp}} percentage points). This assumes the annual-contract churn rate applies causally to switchers, which the data cannot verify — selection effects are likely. It is hypothesis sizing only.
""",
    "838bbc0c": r"""### Limitations

- **Observational and cross-sectional:** all results are associations, not causal effects. Contract migration and onboarding recommendations must be tested in randomised pilots. Satisfaction, usage, competitor offers, discounts, service quality, acquisition channel and region are not in the dataset.
- **Selection effects in the cost table:** annual-contract customers differ from month-to-month customers in many ways; the observed 42.0 vs 18.0 month (one-year) and 56.7 vs 18.0 month (two-year) tenure gaps are not causal estimates. The table also ignores margin, incentive cost and campaign cost, and assumes the target contract's average monthly charge applies for the whole tenure gap.
- **Statistical significance vs practical importance:** n = 7,043 makes small effects significant (e.g. service-count ρ = −0.06). Effect sizes are reported alongside every test. Benjamini–Hochberg correction is applied within two families: the 6 statistical tests (all 6 survive; all q < 0.0001) and the 21 model coefficients (**14 survive**). Fiber optic now survives clearly (OR 2.465, q < 0.0001) after removing collinear `MonthlyCharges`; `InternetService_No` also survives (OR 0.448, q < 0.0001). OnlineBackup is **not** significant on the real data (p = 0.140), unlike the previous synthetic run.
- **Model limits:** pseudo R² = 0.282; holdout AUC 0.839, 5-fold CV AUC 0.843 ± 0.008. No interactions, non-linear terms, calibration or cost-based threshold tuning; the default 0.5 threshold misses about {{missed_pct}} of churners (recall 0.527). `TotalCharges` is excluded because it is collinear with `tenure × MonthlyCharges` (r = 0.9996). `MonthlyCharges` is excluded from the main model because its candidate-model VIF is 862.66; after dropping it, the maximum VIF is 2.79. A sensitivity model that drops the eight service flags instead keeps `MonthlyCharges` at max VIF 7.85 and still gives Fiber OR 2.38 (BH q < 0.0001). `Contract_Unknown` is included only for data with `Unknown` contracts (synthetic fixtures); the real file has none, so the real model has 21 predictors. The price coefficient is therefore not estimated; no causal price conclusion is possible from this specification.
- **Cleaning assumptions:** 11 blank `TotalCharges` values (all with tenure = 0) are filled as `tenure × MonthlyCharges = $0`; the 11 resulting zero totals are kept. No rows are dropped from the real dataset. The synthetic messy fixture supports tests of the other cleaning rules (category casing, negative tenure, sentinel charges, duplicates) but is not used for findings.
- **No time dimension:** the IBM dataset is a cross-section; it cannot show when churn happens, trends or seasonality.
- **Dataset scope:** one public telecom dataset; results describe this dataset only and are not a benchmark for all telecom markets.

### Suggested next steps

1. Run a randomised contract-migration pilot with a holdout, pre-registering churn over 12–24 months and incremental net revenue net of incentives and margin.
2. Collect service-quality, satisfaction and support-usage features to investigate the fiber-optic association.
3. Evaluate the model on a newer cohort, add calibration and cost-based thresholds, and compare against regularised regression / gradient boosting. Use it to prioritise retention outreach, never as an automatic churn verdict.
""",
}

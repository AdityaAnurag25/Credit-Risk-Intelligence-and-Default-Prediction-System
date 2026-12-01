# Project Summary: Credit Risk Intelligence & Default Prediction

## Problem

Estimate, at application time, the probability that a LendingClub consumer loan is charged off, and turn
that probability into a lending decision a credit team could act on: approve, send to manual review, or
reject, with reasons. The model must use only information available before issuance and be validated the
way it would be deployed, on vintages later than those it was trained on.

## Data and target

- LendingClub loan data (Kaggle `adarshsng/lending-club-loan-data-csv`), 145 columns, issued 2007-06 to
  2018-12. This export has no FICO columns.
- Target: `Charged Off` = 1, `Fully Paid` = 0; unresolved loans are excluded.
- Training window: vintages whose labels are mature, i.e. at least 90% resolved, giving 699,694 loans:
  36-month loans issued up to 2016-01 and 60-month loans up to 2014-01.
- Chronological 70 / 15 / 15 split on `issue_d`: train 2007-06 to 2015-05 (489,785), validation
  2015-05 to 2015-10 (104,954), test 2015-10 to 2016-01 (104,955). Default rate about 15% in each.

## Approach

1. **Leakage removal.** 40 post-issuance columns are listed (38 present in this export): payments,
   recoveries, outstanding principal, last-payment dates, hardship and settlement fields, `funded_amnt`.
   `desc`, `title`, `zip_code` and `addr_state` are excluded by design (free text; geographic fair-lending
   proxies).
2. **Features.** Application-time loan, borrower and bureau fields plus 12 engineered ratios and buckets;
   77 features after dropping 28 all-missing and 3 constant columns.
3. **Train-only preprocessing.** Medians, category vocabularies and loan-size quartiles are fitted on the
   training split only and exported, so the API encodes exactly as training did.
4. **Models.** Logistic Regression and Random Forest (`class_weight="balanced"`) and XGBoost
   (`scale_pos_weight` = 5.71). No resampling.
5. **Calibration.** Isotonic regression on the validation split.
6. **Validation.** AUC, KS, Gini, Brier, PSI (scores and top features), per-vintage AUC, SHAP global
   importance and per-application reason codes; all logged to MLflow.
7. **Productionisation.** FastAPI `/score` and `/health`, Streamlit dashboard, multi-stage Docker image,
   Compose with PostgreSQL, MLflow registry, Evidently drift report, GitHub Actions CI (ruff, pytest,
   smoke training, Docker build), pre-commit hooks.

## Results (test split)

| Model | ROC-AUC | KS | Gini | Brier raw → calibrated |
|---|---|---|---|---|
| Logistic Regression | 0.704 | 0.295 | 0.408 | 0.1962 → 0.1172 |
| Random Forest | 0.704 | 0.296 | 0.408 | 0.1931 → 0.1173 |
| **XGBoost (champion v5)** | **0.713** | **0.309** | **0.426** | **0.1950 → 0.1164** |

- A constant forecast at the training base rate (14.9%) scores a Brier of 0.1258; the calibrated champion
  scores 0.1164.
- Per-vintage AUC of the calibrated PD across the four test months: 0.706 to 0.717.
- Score PSI between train and test: 0.044 (stable).
- The earlier, leakage-inflated pipeline reported an AUC of about 0.82; the honest figure is 0.713, in the
  usual range for application-time LendingClub models.

## Key findings

1. **Three hardship columns were leaking.** `deferral_term`, `payment_plan_start_date` and
   `orig_projected_additional_accrued_interest` belong to the hardship program but lack the `hardship_`
   prefix, so a prefix-based filter missed them. They are populated only for loans that entered hardship
   after issuance. Removing them cost 0.0030 AUC (0.7184 to 0.7154 in the audit); removing all seven
   columns (these three plus the four excluded by design) cost 0.0047. A small number, but a real leak.
2. **Immature labels inflated and skewed the old test set.** The old split tested on 2017-01 to 2018-12
   vintages, most of which were still open. The resolved subset of a young vintage over-represents fast
   defaulters and early prepayers, so the old test set was not representative and its numbers (AUC 0.719,
   calibrated Brier 0.149) were not comparable to deployment. 60-month loans take longer to resolve, so
   the window is term-aware: the 60-month cutoff (2014-01) is two years earlier than the 36-month one
   (2016-01).
3. **A train/serve parity test found six columns miscoded at serving time.** The test pushes the same raw
   records through the training path and through the API's feature builder and compares every column. In
   the old pipeline six columns came out differently at serving time (bucket vocabularies and quartile edges
   reconstructed in the API rather than taken from training). Serving now reuses the exported training
   encoders, and the test guards against regressions.

## Decision policy

- **Decision (absolute PD cut-offs):** Approve below 0.20, Reject at or above 0.35, Manual Review between.
  0.35 is where the validation segment's default rate reaches about 40%, rounded down.
- **Risk band (relative):** edges 0.07 / 0.10 / 0.15 / 0.22, rounded validation quintiles.

| Decision (test) | Share | Default rate | Mean PD |
|---|---|---|---|
| Approve | 78.4% | 10.6% | 10.2% |
| Manual Review | 18.8% | 27.7% | 26.4% |
| Reject | 2.8% | 43.3% | 40.2% |

Default rates rise monotonically across the five bands on test, from 4.4% (Very Low) to 29.8% (Very High).
The reject tier defaults at about four times the approve tier's rate.

## Limitations

- No out-of-time test for 60-month loans; the test window (2015-10 to 2016-01) is short and 36-month only.
- Joint applications unsupported; 28 later-introduced bureau and co-applicant features were dropped as
  all-missing.
- Positional split boundaries share a month between splits.
- Post-2016 vintages excluded because their labels are immature.
- Thresholds not profit-optimised; fairness not audited beyond excluding `zip_code` and `addr_state`.
- Isotonic calibration can output exactly 0 or 1; band edges were rounded from the previous champion's
  quintiles (24 / 15 / 17 / 20 / 24% of validation loans).
- Warehouse `loan_id` is the CSV row number.

## Next steps

- Fixed-horizon labels (default within N months of issue) so recent vintages and 60-month loans can enter
  an out-of-time test.
- Profit-based threshold selection using loss given default and interest margin.
- A fairness audit (e.g. approval and error rates by available proxies).
- Support for joint applications once enough co-applicant history exists.
- Month-aligned split boundaries and a longer test window.
- A hosted API deployment, serving the committed `models/` artifacts without a local MLflow store.

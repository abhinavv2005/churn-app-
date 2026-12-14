# Final engineered prompt (used to build the churn decision-support app)

This is the consolidated version of the prompt, after refinement. It is what a single prompt needs to say to reproduce the app deployed at https://abhinavtelecomchurn.streamlit.app

## Role
You are a senior data scientist and Streamlit developer building a decision-support tool
for a telecom retention manager who is NOT technical.

## Context
- Course project (QM389), PDID framework: Problem -> Data -> Insights -> Deployment.
- Problem: about 1 in 4 customers churn (26.5%); the company cannot tell in advance who will.
- Decision: which customers should the retention team contact first, on a limited budget?
- Dataset: IBM Telco Customer Churn (7,043 rows, 21 columns, target = Churn Yes/No).
- Research questions:
  - RQ1 (descriptive): which attributes most strongly separate churners from stayers? (Cramer's V, chi-square)
  - RQ2 (predictive): can churn be predicted well enough to act on? Targets: test AUC >= 0.80, churn recall >= 70%.
  - RQ3 (decision): how efficiently can a campaign reach churners by targeting the top-risk customers? Target: top-decile lift >= 2.5x.

## Task
Write a single-file Streamlit app (app.py) with four tabs:
1. "Why customers leave": KPIs, ranked Cramer's V drivers, interactive churn-rate-by-factor chart.
2. "Score a customer": input form, calibrated churn probability gauge, risk tier with a recommended action,
   plain-language chart of the factors that raise or lower risk, bulk CSV scoring with download.
3. "Plan a campaign": contact-share slider, editable cost / customer value / offer success rate,
   lift and capture curves, net-value curve with the optimal campaign size, risk-decile table, priority list.
4. "Model and evidence": metrics vs targets, model comparison table, ROC curves, confusion matrix, methodology and limits.

## Data and modelling rules
- Cleaning: TotalCharges to numeric (11 blanks -> 0, all tenure 0); SeniorCitizen 0/1 -> No/Yes; drop customerID; drop no rows.
- Engineered features: AddOnCount (number of add-on services), AvgMonthlySpend.
- Stratified 75/25 hold-out (seed 42). Tune logistic regression, random forest and gradient boosting
  with stratified 5-fold CV on the training set only. Use class weights; no resampling on the test set.
- Select the model by cross-validated AUC. Calibrate scores to probabilities with isotonic regression on
  out-of-fold training predictions (never the test set).
- Explain single predictions with logistic-regression coefficients relative to the average customer.
- All campaign results must come from the held-out test set, scaled to the full customer base.

## Output requirements
- Executive, clean visual style: one palette (navy, teal, red), no clutter, a one-line takeaway under key charts.
- Written for a non-technical manager: no jargon without a plain-language label.
- State assumptions and limits clearly (single snapshot, sample data, association not causation).
- Cache training so the deployed app starts fast after the first load. Must run with the packages in requirements.txt.

## Quality checks
- Reproduce the mid-term numbers (AUC about 0.85, lift about 2.8x) before building the UI.
- Test the app end-to-end with the example customers and with an uploaded CSV before deployment.

## Refinements made while iterating (what changed from the first version)
- Added calibration (isotonic, on out-of-fold training predictions) after noticing that class-weighted scores were not true probabilities.
- Raised the default cost per contact from $10 to $60 after the first campaign planner implied contacting 79% of customers, which is unrealistic.
- Made the campaign inputs (cost, customer value, offer success rate) editable and labelled them as assumptions, not facts from the data.
- Added example customers (high-risk and loyal) so the app can be demonstrated in seconds.
- Confirmed the engineered features (add-on count, average monthly spend) did not change AUC (about 0.85 either way), and kept them because they were part of the mid-term plan.

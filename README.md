# Classification: Ranking Is Not Calibration

## Objective
I investigated why a model can rank borrowers well while giving inaccurate default probabilities, and how this affects lending decisions.

## Methodology
- I simulated 8,000 loans and fitted logistic regression and random forest models.
- I compared AUC, Brier scores, reliability diagrams and prediction ranges.
- I retrained the forest on a balanced sample containing equal numbers of defaults and repaid loans.
- I fitted Platt scaling and isotonic regression on held-out calibration rows and assessed them on separate evaluation rows.
- I compared decision costs when a missed default costs eight times as much as a false alarm.
- I calculated expected calibration error using equal-width bins.
- I completed `src/classify_tools.py` to report discrimination, calibration and decision costs separately.
- I examined calibration drift after an increase in the underlying default risk.

## Key Findings
- Logistic regression achieved a test AUC of 0.8389, compared with 0.8232 for the original forest. The forest’s largest predicted probability was 0.735.
- Squaring the forest’s probabilities left AUC unchanged but increased its Brier score from 0.0927 to 0.1111.
- The balanced forest achieved a test AUC of 0.8249, but its mean predicted default rate was 38.8%, compared with an observed rate of 13.3%.
- On the evaluation rows, Platt scaling reduced the balanced forest’s Brier score from 0.1710 to 0.0930 and expected calibration error from 0.2613 to 0.0242. AUC remained 0.8178.
- At the cost-based threshold of 1/9, Platt scaling reduced cost from 791.7 to 508.3 false-positive cost units per 1,000 decisions, a saving of 283.3.
- The raw-score threshold selected using calibration rows was 0.52. Its cost on the evaluation rows was 491.7 per 1,000 decisions.

## Optional Extension: Calibration Drift
I increased the true model’s intercept while keeping its slopes and feature distribution unchanged. The new default rate was 24.72%, but the original model’s mean prediction was 13.04%.

An intercept correction of 1.06 reduced expected calibration error from 0.1169 to 0.0123, while AUC remained 0.8153. I used the same new outcomes to estimate and assess this correction, so these results are descriptive rather than an independent evaluation.

## Files
- `lab-ch17-diagnostic.ipynb`: completed diagnoses, calculations, chart and optional extension.
- `src/classify_tools.py`: functions for discrimination, calibration and decision-cost reporting.

## Reproducibility
Run the notebook from top to bottom. It uses NumPy, pandas, matplotlib and scikit-learn 1.8 or later.

I documented an absolute tolerance of 0.00002 for three checks against model-generated ECE reference values because of small numerical differences across environments. The hand-worked examples and structural checks are unchanged.

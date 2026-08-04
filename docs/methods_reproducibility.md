# Methods Reproducibility

Run analyses from the repository root after installing `requirements.txt`.

## Main Analysis Driver

`scripts/ml_paper_local.py` is the converted local analysis driver from the original notebook workflow. It performs preprocessing, cross-validated model evaluation, feature analyses, and SHAP-related interpretation for the six-feature input table.

## Stability Selection

`scripts/feature_selection_4methods.py` runs the four-method feature selection workflow on the full primary cohort. `scripts/bootstrap_within_cv_selection.py` performs nested bootstrap-within-CV stability selection with train-fold-only imputation.

## Validation

`scripts/validation_analysis.py` performs repeated holdout validation using shared helper functions in `scripts/leakfree_evaluation.py`.

## Clinical vs Combined Comparison

`scripts/corrected_ttest_100iter.py` performs the corrected resampled t-test comparisons for clinical-only versus combined clinical/coagulation predictors.

## Final Model and Calculator

The final point-of-care calculator uses the Elastic Net model coefficients stored in `calculator/model_coefficients.json` and embedded in `calculator/mortality_calculator.html`. Logistic regression and other models are retained only as comparative models in the analysis scripts.

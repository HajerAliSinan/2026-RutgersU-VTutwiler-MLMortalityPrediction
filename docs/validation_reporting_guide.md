# Validation Reporting Guide

Recommended reporting elements for this small-cohort medical ML analysis:

- Cohort size, outcome counts, and feature set.
- Repeated stratified cross-validation setup.
- Holdout validation setup and number of repeated splits.
- AUROC, AUPRC, F1, sensitivity, specificity, and calibration where available.
- Clinical-only versus clinical plus coagulation comparison using the corrected resampled t-test.
- Clear statement that the calculator is research-use-only pending external validation.

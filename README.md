# Trauma Coagulation Mortality Prediction

This repository contains the code, pseudonymized primary cohort data, model coefficients, and calculator artifacts for a severe trauma mortality prediction study evaluating whether coagulation biomarkers improve prediction beyond clinical variables.

The analysis uses a primary cohort of 63 trauma patients and a 50-biomarker panel spanning clinical variables and coagulation phenotyping. The final reduced panel contains six predictors: GCS, aPTT, D-dimer, Injury Severity Score, rheological clotting rate, and fibrinogen.

## Repository Structure

- `data/`: Pseudonymized primary cohort CSV files. Original Study IDs have been replaced with `Patient01` through `Patient63`.
- `scripts/`: Analysis scripts for model training, stability selection, validation, corrected t-tests, final model fitting, and coefficient export.
- `calculator/`: Static mortality risk calculator and exported model coefficients.
- `docs/`: Reproducibility notes and manuscript-to-code mapping.
- `outputs/`: Generated locally when analyses are run; ignored by git.

## Quick Start

Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run scripts from the repository root, for example:

```bash
python scripts/ml_paper_local.py
python scripts/feature_selection_4methods.py
python scripts/bootstrap_within_cv_selection.py
python scripts/validation_analysis.py
python scripts/corrected_ttest_100iter.py
python scripts/final_ensemble_model.py
```

The calculator can be opened directly from `calculator/mortality_calculator.html`.

## Research Use Notice

This repository is for research and manuscript reproducibility only. The calculator is not validated for clinical deployment and should not be used for patient care decisions.

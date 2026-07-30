#!/usr/bin/env python3
"""
Multiple-Run Validation Analysis
Tests model stability across different random holdout sets
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score, average_precision_score
from leakfree_evaluation import (
    dated_filename,
    evaluate_holdout_runs,
    get_default_classifiers,
    get_output_dir,
    load_dataset,
)

print("="*80)
print("MULTIPLE-RUN VALIDATION ANALYSIS")
print("Tests model robustness across different random holdout sets")
print("="*80)

# Load your imputed data - using 6-feature dataset from stability selection
filename = "1.19.26 BME and Clinical - 6 Features.csv"
OUTPUT_STEM = "multiple_runs_validation_6_features"


def run_updated_validation():
    """Leak-free holdout validation with train-only imputation."""
    output_dir = get_output_dir(Path(__file__).resolve().parent)
    patient_ids, X_raw, y, _ = load_dataset(filename, drop_rts=True)
    classifiers = get_default_classifiers()

    print(f"\nLoaded dataset: {filename}")
    print(f"Patients: {len(y)}")
    print(f"Features: {X_raw.shape[1]}")
    print(f"Deaths: {int(y.sum())}")

    results_df = evaluate_holdout_runs(
        X_raw,
        y,
        patient_ids,
        classifiers=classifiers,
        n_runs=10,
        holdout_size=10,
        target_sensitivity=0.90,
    )

    summary = (
        results_df.groupby("Model")
        .agg(
            {
                "Accuracy": ["mean", "std", "min", "max", "median"],
                "AUC": ["mean", "std", "min", "max"],
                "PRAUC": ["mean", "std", "min", "max"],
                "Correct": "mean",
                "Misclassified": "mean",
            }
        )
        .round(4)
    )

    output_excel = output_dir / dated_filename(OUTPUT_STEM, ".xlsx")
    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary")
        results_df.to_excel(writer, sheet_name="All_Runs", index=False)
        for model_name in classifiers.keys():
            model_df = results_df[results_df["Model"] == model_name]
            model_df.to_excel(writer, sheet_name=model_name[:31], index=False)

    print("=" * 80)
    print(f"✅ Results exported to: {output_excel}")
    print("=" * 80)

    print("\n📊 INTERPRETATION:")
    print("  - Mean AUC shows holdout generalization performance")
    print("  - Std deviation shows stability across independent test sets")
    print("  - Compare to dated leak-free CV outputs from ml_paper_local.py")


if __name__ == "__main__":
    run_updated_validation()
    raise SystemExit(0)

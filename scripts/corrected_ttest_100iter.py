#!/usr/bin/env python3
"""
Corrected Resampled T-Test (Nadeau & Bengio, 2003)
Applied to 100 iterations of 5-fold CV

Reference: Nadeau, C., & Bengio, Y. (2003). Inference for the Generalization Error.
Machine Learning, 52(3), 239-281.

This test accounts for the correlation between CV folds due to overlapping training sets.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from scipy import stats
import warnings
from leakfree_evaluation import (
    dated_filename,
    get_balanced_classifiers,
    get_cv_auc_average_over_models,
    get_output_dir,
    load_dataset,
)
warnings.filterwarnings('ignore')

# ============================================================================
# FEATURE DEFINITIONS
# ============================================================================

CLINICAL_FEATURES = [
    'Injury Mechanism', 'Injury Pattern', 'Injury Severity Score (ISS)',
    'etoh', 'hgb', 'bicarb', 'sbp', 'dbp', 'hr', 'sat', 'rr', 'gcs',
    'thora', 'arrest', 'blood24', 'airway', 'hemorrhage', 'tbi_sci___1',
    'tbi_sci___2', 'dvt', 'pe', 'stroke', 'mi_new'
]


def corrected_resampled_ttest(diffs, n_train, n_test, n_iterations):
    """
    Corrected resampled t-test (Nadeau & Bengio, 2003)
    """
    n = len(diffs)
    mean_diff = np.mean(diffs)
    var_diff = np.var(diffs, ddof=1)

    if var_diff == 0:
        return 0, 1.0

    correction = (1 / n) + (n_test / n_train)
    t_stat = mean_diff / np.sqrt(correction * var_diff)
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1))

    return t_stat, p_value


def run_updated_corrected_ttest():
    """Leak-free dated corrected t-test outputs."""
    print("=" * 80)
    print("CORRECTED RESAMPLED T-TEST (LEAK-FREE OUTPUTS)")
    print("=" * 80)

    output_dir = get_output_dir(Path(__file__).resolve().parent)
    _, X_gcs15, y_gcs15, _ = load_dataset(
        "7.24.25 BME and Clinical for ML trauma prediction study - 50_features_36ppl.csv",
        drop_rts=True,
    )
    _, X_full, y_full, _ = load_dataset(
        "7.24.25 BME and Clinical - Correct_BME_Clinical.csv",
        drop_rts=True,
    )

    def get_feature_columns(X, feature_list):
        available = []
        for col in X.columns:
            for feat in feature_list:
                if feat.lower() in col.lower() or col.lower() in feat.lower():
                    available.append(col)
                    break
        return list(set(available))

    X_gcs15_clin = X_gcs15[get_feature_columns(X_gcs15, CLINICAL_FEATURES)]
    X_full_clin = X_full[get_feature_columns(X_full, CLINICAL_FEATURES)]

    n_iterations = 100
    n_folds = 5
    aucs_gcs15_clin = []
    aucs_gcs15_comb = []
    aucs_full_clin = []
    aucs_full_comb = []

    for i in range(n_iterations):
        seed = i + 42
        classifiers = get_balanced_classifiers(seed)
        aucs_gcs15_clin.append(get_cv_auc_average_over_models(X_gcs15_clin, y_gcs15.values, classifiers, seed, n_folds=n_folds, imputer_kind="median"))
        aucs_gcs15_comb.append(get_cv_auc_average_over_models(X_gcs15, y_gcs15.values, classifiers, seed, n_folds=n_folds, imputer_kind="median"))
        aucs_full_clin.append(get_cv_auc_average_over_models(X_full_clin, y_full.values, classifiers, seed, n_folds=n_folds, imputer_kind="median"))
        aucs_full_comb.append(get_cv_auc_average_over_models(X_full, y_full.values, classifiers, seed, n_folds=n_folds, imputer_kind="median"))

    aucs_gcs15_clin = np.array(aucs_gcs15_clin)
    aucs_gcs15_comb = np.array(aucs_gcs15_comb)
    aucs_full_clin = np.array(aucs_full_clin)
    aucs_full_comb = np.array(aucs_full_comb)

    n_train_avg = int(0.8 * (len(y_gcs15) + len(y_full)) / 2)
    n_test_avg = int(0.2 * (len(y_gcs15) + len(y_full)) / 2)
    n_train_gcs15 = int(0.8 * len(y_gcs15))
    n_test_gcs15 = int(0.2 * len(y_gcs15))
    n_train_full = int(0.8 * len(y_full))
    n_test_full = int(0.2 * len(y_full))

    diffs_test1 = aucs_full_clin - aucs_gcs15_clin
    diffs_test2 = aucs_gcs15_comb - aucs_gcs15_clin
    diffs_test3 = aucs_full_comb - aucs_full_clin

    t1, p1 = corrected_resampled_ttest(diffs_test1, n_train_avg, n_test_avg, n_iterations)
    t2, p2 = corrected_resampled_ttest(diffs_test2, n_train_gcs15, n_test_gcs15, n_iterations)
    t3, p3 = corrected_resampled_ttest(diffs_test3, n_train_full, n_test_full, n_iterations)

    results = [
        {
            "Comparison": "Clinical (GCS<15) vs Clinical (Full)",
            "AUC_1_Mean": np.mean(aucs_gcs15_clin),
            "AUC_1_SD": np.std(aucs_gcs15_clin),
            "AUC_2_Mean": np.mean(aucs_full_clin),
            "AUC_2_SD": np.std(aucs_full_clin),
            "Mean_Diff": np.mean(diffs_test1),
            "t_statistic": t1,
            "p_value": p1,
            "Significant": p1 < 0.05,
        },
        {
            "Comparison": "Clinical vs Combined (GCS<15)",
            "AUC_1_Mean": np.mean(aucs_gcs15_clin),
            "AUC_1_SD": np.std(aucs_gcs15_clin),
            "AUC_2_Mean": np.mean(aucs_gcs15_comb),
            "AUC_2_SD": np.std(aucs_gcs15_comb),
            "Mean_Diff": np.mean(diffs_test2),
            "t_statistic": t2,
            "p_value": p2,
            "Significant": p2 < 0.05,
        },
        {
            "Comparison": "Clinical vs Combined (Full)",
            "AUC_1_Mean": np.mean(aucs_full_clin),
            "AUC_1_SD": np.std(aucs_full_clin),
            "AUC_2_Mean": np.mean(aucs_full_comb),
            "AUC_2_SD": np.std(aucs_full_comb),
            "Mean_Diff": np.mean(diffs_test3),
            "t_statistic": t3,
            "p_value": p3,
            "Significant": p3 < 0.05,
        },
    ]

    output_file = output_dir / dated_filename("corrected_ttest_all_raw_data", ".xlsx")
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        pd.DataFrame(
            {
                "Iteration": range(1, n_iterations + 1),
                "Seed": [i + 42 for i in range(n_iterations)],
                "GCS15_Clinical_AUC": aucs_gcs15_clin,
                "GCS15_Combined_AUC": aucs_gcs15_comb,
                "GCS15_Diff_CombMinusClin": diffs_test2,
                "Full_Clinical_AUC": aucs_full_clin,
                "Full_Combined_AUC": aucs_full_comb,
                "Full_Diff_CombMinusClin": diffs_test3,
                "CrossDataset_Diff_Clinical_FullMinusGCS15": diffs_test1,
            }
        ).to_excel(writer, sheet_name="Raw_AUCs_100_Iterations", index=False)
        pd.DataFrame(results).to_excel(writer, sheet_name="Corrected_TTest_Results", index=False)
        pd.DataFrame(
            {
                "Parameter": [
                    "Statistical Test",
                    "N_Iterations",
                    "N_Folds_per_Iteration",
                    "GCS15_n_patients",
                    "Full_n_patients",
                    "RTS_Removed_If_Present",
                ],
                "Value": [
                    "Corrected Resampled T-Test",
                    n_iterations,
                    n_folds,
                    len(y_gcs15),
                    len(y_full),
                    "Yes",
                ],
            }
        ).to_excel(writer, sheet_name="Methodology_Parameters", index=False)

    pd.DataFrame(results).to_excel(output_dir / dated_filename("corrected_ttest_results", ".xlsx"), index=False)
    pd.DataFrame(
        {
            "Iteration": range(1, n_iterations + 1),
            "GCS15_Clinical_AUC": aucs_gcs15_clin,
            "GCS15_Combined_AUC": aucs_gcs15_comb,
            "GCS15_Diff": diffs_test2,
            "Full_Clinical_AUC": aucs_full_clin,
            "Full_Combined_AUC": aucs_full_comb,
            "Full_Diff": diffs_test3,
        }
    ).to_excel(output_dir / dated_filename("corrected_ttest_iteration_data", ".xlsx"), index=False)

    print(f"\nSaved dated corrected t-test outputs to {output_dir}")
    print(f"  • {output_file.name}")


if __name__ == "__main__":
    run_updated_corrected_ttest()
    raise SystemExit(0)

#!/usr/bin/env python3
"""
Bootstrap-within-CV workflow with nested 4-method stability selection.

This script runs only the bootstrap-within-CV branch:
- outer 5x10 repeated stratified CV
- inner 50 stratified bootstrap samples at 75% of the outer-training fold
- nested 4-method stability selection inside each outer fold
- outer-fold evaluation for 2/4, 3/4, and 4/4 selector-agreement feature sets

Outputs are written to a new dated results folder and can be compiled after
per-analysis runs complete.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from xgboost import XGBClassifier


DATE_TAG = "4.28.26"
OUTPUT_DIR_NAME = f"results_bootstrap_within_cv_selection_{DATE_TAG}"
NO_RESTRICTION_DATE_TAG = "5.1.26"
NO_RESTRICTION_DIR_NAME = f"no_restriction_updates_{NO_RESTRICTION_DATE_TAG}"

OUTER_CV_SPLITS = 5
OUTER_CV_REPEATS = 10
INNER_BOOTSTRAPS = 50
BOOTSTRAP_FRACTION = 0.75
SELECTION_THRESHOLD = 0.75
TARGET_SENSITIVITY = 0.90
BASE_SEED = 42
AGREEMENT_LEVELS = [2, 3, 4]

FULL_COHORT_FILE = "7.24.25 BME and Clinical - Correct_BME_Clinical.csv"
GCS_COHORT_FILE = "7.24.25 BME and Clinical for ML trauma prediction study - 50_features_36ppl.csv"

FULL_COHORT_SIX_FEATURES = [
    "gcs",
    "Ddimer Conc (ug/mL)",
    "Injury Severity Score (ISS)",
    "Clotting Rate (Pa/s)",
    "ptt",
    "Fibrinogen (mg/mL)",
]

GCS_COHORT_SIX_FEATURES = [
    "Fibrinogen (mg/mL)",
    "ptt",
    "Clotting Rate (Pa/s)",
    "Ddimer Conc (ug/mL)",
    "dbp",
    "Maximum Stiffness (Pa)",
]

METHOD_COLUMNS = ["RandomForest", "MutualInfo", "ExtraTrees", "SelectKBest"]


def ensure_output_dir() -> Path:
    output_dir = Path(__file__).resolve().parent / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def ensure_no_restriction_output_dir(output_dir: Path) -> Path:
    no_restriction_dir = output_dir / NO_RESTRICTION_DIR_NAME
    no_restriction_dir.mkdir(parents=True, exist_ok=True)
    return no_restriction_dir


def dated_filename(stem: str, suffix: str) -> str:
    return f"{stem}_{DATE_TAG}{suffix}"


def no_restriction_filename(stem: str, suffix: str) -> str:
    return f"{stem}_{NO_RESTRICTION_DATE_TAG}{suffix}"


def clean_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.map(lambda x: pd.to_numeric(str(x).replace("*", ""), errors="coerce"))


def remove_rts_columns(df: pd.DataFrame) -> pd.DataFrame:
    rts_cols = [col for col in df.columns if col.lower() == "rts"]
    if rts_cols:
        df = df.drop(columns=rts_cols)
    return df


def load_dataset(filepath: str, drop_rts: bool = False):
    filepath = Path(filepath)
    if not filepath.is_absolute():
        filepath = Path(__file__).resolve().parents[1] / "data" / filepath
    raw_df = pd.read_csv(filepath, header=0)
    patient_ids = raw_df.iloc[:, 0].copy()
    df = clean_numeric_frame(raw_df.iloc[:, 1:]).copy()
    if drop_rts:
        df = remove_rts_columns(df)
    X_raw = df.iloc[:, :-1].copy()
    y = df.iloc[:, -1].astype(int).copy()
    return patient_ids, X_raw, y, df


def bootstrap_sample_size(n_rows: int) -> int:
    return max(2, int(np.ceil(BOOTSTRAP_FRACTION * n_rows)))


def get_default_classifiers(random_state: int = 42) -> dict[str, object]:
    return {
        "Logistic Regression (L2)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        penalty="l2",
                        C=1.0,
                        max_iter=1000,
                        random_state=random_state,
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "Elastic Net": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        penalty="elasticnet",
                        l1_ratio=0.5,
                        C=1.0,
                        solver="saga",
                        max_iter=2000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=3,
            min_samples_split=6,
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=random_state,
            eval_metric="logloss",
            use_label_encoder=False,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=200,
            depth=4,
            learning_rate=0.05,
            l2_leaf_reg=3,
            random_state=random_state,
            verbose=0,
            thread_count=-1,
        ),
    }


def fit_iterative_imputer(X_train_raw: pd.DataFrame, X_test_raw: pd.DataFrame):
    imputer = IterativeImputer(max_iter=5, random_state=42)
    X_train_imp = pd.DataFrame(
        imputer.fit_transform(X_train_raw),
        columns=X_train_raw.columns,
        index=X_train_raw.index,
    )
    X_test_imp = pd.DataFrame(
        imputer.transform(X_test_raw),
        columns=X_test_raw.columns,
        index=X_test_raw.index,
    )
    return X_train_imp, X_test_imp


def choose_threshold_from_training(model, X_train: pd.DataFrame, y_train: pd.Series, target_sensitivity: float = 0.90) -> float:
    try:
        try:
            probs_train = model.predict_proba(X_train)[:, 1]
        except Exception:
            probs_train = model.decision_function(X_train)

        if len(np.unique(y_train)) != 2:
            return 0.5

        fpr_tr, tpr_tr, thr_tr = roc_curve(y_train, probs_train)
        valid = np.where(tpr_tr >= target_sensitivity)[0]
        if len(valid) == 0:
            best_idx = np.argmax(tpr_tr)
        else:
            best_idx = valid[np.argmin(fpr_tr[valid])]
        return float(thr_tr[best_idx])
    except Exception:
        return 0.5


def predict_probabilities(model, X_test: pd.DataFrame) -> np.ndarray:
    try:
        return model.predict_proba(X_test)[:, 1]
    except Exception:
        return model.decision_function(X_test)


def safe_auc(y_true: pd.Series, probs: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, probs))
    except ValueError:
        return float("nan")


def safe_prauc(y_true: pd.Series, probs: np.ndarray) -> float:
    try:
        return float(average_precision_score(y_true, probs))
    except ValueError:
        return float("nan")


def compute_threshold_metrics(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "auc": safe_auc(y_true, probs),
        "prauc": safe_prauc(y_true, probs),
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "f1": f1_score(y_true, preds, zero_division=0),
        "threshold": float(threshold),
    }


def build_analysis_sets() -> list[dict[str, object]]:
    patient_ids_full, X_full, y_full, _ = load_dataset(FULL_COHORT_FILE, drop_rts=True)
    patient_ids_gcs, X_gcs, y_gcs, _ = load_dataset(GCS_COHORT_FILE, drop_rts=True)

    full_six = [feat for feat in FULL_COHORT_SIX_FEATURES if feat in X_full.columns]
    gcs_six = [feat for feat in GCS_COHORT_SIX_FEATURES if feat in X_gcs.columns]

    return [
        {
            "analysis_id": "full_cohort_full",
            "label": "Full cohort | full feature set",
            "X": X_full.copy(),
            "y": y_full.copy(),
            "patient_ids": patient_ids_full.copy(),
            "source_file": FULL_COHORT_FILE,
            "feature_set": "full",
        },
        {
            "analysis_id": "full_cohort_6feature",
            "label": "Full cohort | fixed 6-feature panel",
            "X": X_full[full_six].copy(),
            "y": y_full.copy(),
            "patient_ids": patient_ids_full.copy(),
            "source_file": FULL_COHORT_FILE,
            "feature_set": "fixed_6",
        },
        {
            "analysis_id": "gcs_cohort_full",
            "label": "GCS<15 cohort | full feature set",
            "X": X_gcs.copy(),
            "y": y_gcs.copy(),
            "patient_ids": patient_ids_gcs.copy(),
            "source_file": GCS_COHORT_FILE,
            "feature_set": "full",
        },
        {
            "analysis_id": "gcs_cohort_6feature",
            "label": "GCS<15 cohort | fixed 6-feature panel",
            "X": X_gcs[gcs_six].copy(),
            "y": y_gcs.copy(),
            "patient_ids": patient_ids_gcs.copy(),
            "source_file": GCS_COHORT_FILE,
            "feature_set": "fixed_6",
        },
    ]


def run_stability_selection_on_bootstrap(X_boot_imp: pd.DataFrame, y_boot: pd.Series, seed: int) -> pd.DataFrame:
    feature_names = X_boot_imp.columns.tolist()
    n_features = len(feature_names)
    k_select = max(1, n_features // 2)

    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_boot_imp, y_boot)
    rf_selected = (rf.feature_importances_ >= np.median(rf.feature_importances_)).astype(int)

    mi_scores = mutual_info_classif(X_boot_imp, y_boot, random_state=seed)
    mi_selected = (mi_scores >= np.median(mi_scores)).astype(int)

    et = ExtraTreesClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    et.fit(X_boot_imp, y_boot)
    et_selected = (et.feature_importances_ >= np.median(et.feature_importances_)).astype(int)

    selector = SelectKBest(f_classif, k=k_select)
    selector.fit(X_boot_imp, y_boot)
    skb_selected = selector.get_support().astype(int)

    return pd.DataFrame(
        {
            "Feature": feature_names,
            "RandomForest": rf_selected,
            "MutualInfo": mi_selected,
            "ExtraTrees": et_selected,
            "SelectKBest": skb_selected,
        }
    )


def aggregate_fold_selection(bootstrap_rows: list[pd.DataFrame], analysis_id: str, analysis_label: str, repeat_num: int, fold_num: int, outer_fold_id: int) -> pd.DataFrame:
    all_bootstrap_df = pd.concat(bootstrap_rows, ignore_index=True)
    probability_df = (
        all_bootstrap_df.groupby("Feature")[METHOD_COLUMNS]
        .mean()
        .reset_index()
    )
    probability_df["Average_Probability"] = probability_df[METHOD_COLUMNS].mean(axis=1)
    probability_df["N_Methods_75pct"] = (probability_df[METHOD_COLUMNS] >= SELECTION_THRESHOLD).sum(axis=1)
    for level in AGREEMENT_LEVELS:
        probability_df[f"Selected_{level}of4"] = probability_df["N_Methods_75pct"] >= level
    probability_df["analysis_id"] = analysis_id
    probability_df["analysis_label"] = analysis_label
    probability_df["repeat"] = repeat_num
    probability_df["fold"] = fold_num
    probability_df["outer_fold_id"] = outer_fold_id
    probability_df = probability_df.sort_values(
        ["N_Methods_75pct", "Average_Probability", "Feature"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return probability_df


def evaluate_thresholded_feature_sets(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    fold_selection_df: pd.DataFrame,
    analysis_id: str,
    analysis_label: str,
    repeat_num: int,
    fold_num: int,
    outer_fold_id: int,
) -> pd.DataFrame:
    rows = []
    classifiers = get_default_classifiers()

    for agreement_level in AGREEMENT_LEVELS:
        selected_features = fold_selection_df.loc[
            fold_selection_df[f"Selected_{agreement_level}of4"], "Feature"
        ].tolist()

        base_row = {
            "analysis_id": analysis_id,
            "analysis_label": analysis_label,
            "repeat": repeat_num,
            "fold": fold_num,
            "outer_fold_id": outer_fold_id,
            "agreement_level": f"{agreement_level}/4",
            "selected_feature_count": len(selected_features),
            "selected_features": "; ".join(selected_features),
        }

        if not selected_features:
            for model_name in classifiers.keys():
                row = dict(base_row)
                row.update(
                    {
                        "model": model_name,
                        "auc": np.nan,
                        "prauc": np.nan,
                        "precision": np.nan,
                        "recall": np.nan,
                        "specificity": np.nan,
                        "f1": np.nan,
                        "threshold": np.nan,
                    }
                )
                rows.append(row)
            continue

        X_train_sel = X_train_raw[selected_features]
        X_test_sel = X_test_raw[selected_features]
        X_train_imp, X_test_imp = fit_iterative_imputer(X_train_sel, X_test_sel)

        for model_name, model_prototype in classifiers.items():
            model = copy.deepcopy(model_prototype)
            model.fit(X_train_imp, y_train)
            probs_test = predict_probabilities(model, X_test_imp)
            threshold = choose_threshold_from_training(
                model,
                X_train_imp,
                y_train,
                TARGET_SENSITIVITY,
            )
            metrics = compute_threshold_metrics(y_test, probs_test, threshold)
            row = dict(base_row)
            row.update({"model": model_name, **metrics})
            rows.append(row)

    return pd.DataFrame(rows)


def summarize_outer_metrics(outer_metrics_df: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []
    group_cols = ["analysis_id", "analysis_label", "agreement_level", "model"]
    for keys, group in outer_metrics_df.groupby(group_cols, sort=False):
        analysis_id, analysis_label, agreement_level, model = keys
        valid = group.dropna(subset=["auc"])
        summary_rows.append(
            {
                "analysis_id": analysis_id,
                "analysis_label": analysis_label,
                "agreement_level": agreement_level,
                "model": model,
                "n_outer_folds": int(group["outer_fold_id"].nunique()),
                "n_valid_folds": int(valid["outer_fold_id"].nunique()),
                "auroc_mean": float(valid["auc"].mean()) if not valid.empty else np.nan,
                "auroc_std": float(valid["auc"].std()) if len(valid) > 1 else np.nan,
                "prauc_mean": float(valid["prauc"].mean()) if not valid.empty else np.nan,
                "precision_mean": float(valid["precision"].mean()) if not valid.empty else np.nan,
                "recall_mean": float(valid["recall"].mean()) if not valid.empty else np.nan,
                "specificity_mean": float(valid["specificity"].mean()) if not valid.empty else np.nan,
                "f1_mean": float(valid["f1"].mean()) if not valid.empty else np.nan,
                "selected_feature_count_mean": float(group["selected_feature_count"].mean()),
            }
        )
    return pd.DataFrame(summary_rows)


def summarize_feature_frequencies(fold_selection_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        fold_selection_df.groupby(["analysis_id", "analysis_label", "Feature"], sort=False)
        .agg(
            RandomForest=("RandomForest", "mean"),
            MutualInfo=("MutualInfo", "mean"),
            ExtraTrees=("ExtraTrees", "mean"),
            SelectKBest=("SelectKBest", "mean"),
            N_Methods_75pct_Mean=("N_Methods_75pct", "mean"),
            OuterFolds_Selected_2of4=("Selected_2of4", "sum"),
            OuterFolds_Selected_3of4=("Selected_3of4", "sum"),
            OuterFolds_Selected_4of4=("Selected_4of4", "sum"),
            OuterFolds_Total=("outer_fold_id", "nunique"),
        )
        .reset_index()
    )
    summary["OuterFold_Frequency_2of4"] = summary["OuterFolds_Selected_2of4"] / summary["OuterFolds_Total"]
    summary["OuterFold_Frequency_3of4"] = summary["OuterFolds_Selected_3of4"] / summary["OuterFolds_Total"]
    summary["OuterFold_Frequency_4of4"] = summary["OuterFolds_Selected_4of4"] / summary["OuterFolds_Total"]
    return summary.sort_values(
        ["analysis_id", "OuterFold_Frequency_4of4", "OuterFold_Frequency_3of4", "OuterFold_Frequency_2of4", "N_Methods_75pct_Mean"],
        ascending=[True, False, False, False, False],
    ).reset_index(drop=True)


def write_pipeline_explanation(output_dir: Path) -> None:
    text = f"""# Bootstrap Within CV With Nested Selection

## Shared settings

- Outer CV: {OUTER_CV_SPLITS} folds x {OUTER_CV_REPEATS} repeats = {OUTER_CV_SPLITS * OUTER_CV_REPEATS} outer folds
- Inner bootstraps per outer fold: {INNER_BOOTSTRAPS}
- Bootstrap fraction: {BOOTSTRAP_FRACTION:.0%}
- Imputation: IterativeImputer fit on training data only
- Selection threshold per method: {SELECTION_THRESHOLD:.0%}
- Selector methods: RandomForest, MutualInfo, ExtraTrees, SelectKBest
- Evaluation feature groups: 2/4, 3/4, and 4/4 methods reaching the {SELECTION_THRESHOLD:.0%} bootstrap threshold

## Pipeline

1. Select one analysis dataset.
2. Create {OUTER_CV_SPLITS * OUTER_CV_REPEATS} outer stratified CV folds.
3. For each outer fold, keep the outer test fold untouched.
4. On the outer training fold only, draw {INNER_BOOTSTRAPS} stratified bootstrap samples at {BOOTSTRAP_FRACTION:.0%}.
5. For each bootstrap sample:
   - fit the imputer on that bootstrap sample only
   - run RandomForest, MutualInfo, ExtraTrees, and SelectKBest
   - record whether each feature was selected by each method
6. Aggregate the {INNER_BOOTSTRAPS} bootstrap runs within the outer fold to obtain method-specific selection probabilities for every feature.
7. For each feature, count how many of the 4 methods reached the {SELECTION_THRESHOLD:.0%} stability threshold.
8. Define fold-specific feature sets for 2/4, 3/4, and 4/4 method agreement.
9. For each agreement level:
   - restrict the outer training and outer test fold to those features
   - fit the imputer on the outer training fold only
   - train each classifier on the outer training fold
   - test on the untouched outer test fold
10. Average metrics across outer folds for the final summaries.

Testing enters this workflow only at the outer held-out CV fold. The inner bootstrap samples are used exclusively inside the outer training partition for feature selection.
"""
    (output_dir / dated_filename("bootstrap_within_cv_selection_pipeline_explanation", ".md")).write_text(text)


def expected_output_files(output_dir: Path, analysis_id: str) -> list[Path]:
    return [
        output_dir / dated_filename(f"{analysis_id}_inner_bootstrap_selection", ".csv"),
        output_dir / dated_filename(f"{analysis_id}_outer_metrics", ".csv"),
        output_dir / dated_filename(f"{analysis_id}_fold_feature_agreement", ".csv"),
        output_dir / dated_filename(f"{analysis_id}_feature_frequency_summary", ".csv"),
        output_dir / dated_filename(f"{analysis_id}_runtime", ".csv"),
    ]


def expected_no_restriction_files(no_restriction_dir: Path, analysis_id: str) -> list[Path]:
    return [
        no_restriction_dir / no_restriction_filename(f"{analysis_id}_no_restriction_outer_metrics", ".csv"),
        no_restriction_dir / no_restriction_filename(f"{analysis_id}_no_restriction_fold_predictions", ".csv"),
        no_restriction_dir / no_restriction_filename(f"{analysis_id}_no_restriction_runtime", ".csv"),
    ]


def evaluate_no_restriction_analysis(analysis: dict[str, object], no_restriction_dir: Path):
    X = analysis["X"]
    y = analysis["y"]
    patient_ids = analysis["patient_ids"]
    outer_cv = RepeatedStratifiedKFold(
        n_splits=OUTER_CV_SPLITS,
        n_repeats=OUTER_CV_REPEATS,
        random_state=BASE_SEED,
    )

    metric_rows = []
    prediction_rows = []
    classifiers = get_default_classifiers()
    start = time.perf_counter()

    print(f"\n=== No-restriction outer-CV evaluation | {analysis['label']} ===")
    for outer_fold_id, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        repeat_num = (outer_fold_id - 1) // OUTER_CV_SPLITS + 1
        fold_num = (outer_fold_id - 1) % OUTER_CV_SPLITS + 1

        X_train_raw = X.iloc[train_idx].reset_index(drop=True)
        X_test_raw = X.iloc[test_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        y_test = y.iloc[test_idx].reset_index(drop=True)
        test_patient_ids = patient_ids.iloc[test_idx].reset_index(drop=True)
        test_source_indices = X.index[test_idx]

        X_train_imp, X_test_imp = fit_iterative_imputer(X_train_raw, X_test_raw)

        for model_name, model_prototype in classifiers.items():
            model = copy.deepcopy(model_prototype)
            model.fit(X_train_imp, y_train)
            probs_test = predict_probabilities(model, X_test_imp)
            threshold = choose_threshold_from_training(
                model,
                X_train_imp,
                y_train,
                TARGET_SENSITIVITY,
            )
            metrics = compute_threshold_metrics(y_test, probs_test, threshold)
            preds_test = (probs_test >= threshold).astype(int)

            metric_rows.append(
                {
                    "analysis_id": analysis["analysis_id"],
                    "analysis_label": analysis["label"],
                    "repeat": repeat_num,
                    "fold": fold_num,
                    "outer_fold_id": outer_fold_id,
                    "agreement_level": "all_features_no_restriction",
                    "selected_feature_count": X.shape[1],
                    "selected_features": "; ".join(X.columns.tolist()),
                    "model": model_name,
                    **metrics,
                }
            )

            for patient_pos, (patient_id, source_idx, y_true, y_prob, y_pred) in enumerate(
                zip(test_patient_ids, test_source_indices, y_test, probs_test, preds_test)
            ):
                prediction_rows.append(
                    {
                        "analysis_id": analysis["analysis_id"],
                        "analysis_label": analysis["label"],
                        "repeat": repeat_num,
                        "fold": fold_num,
                        "outer_fold_id": outer_fold_id,
                        "test_position": patient_pos,
                        "source_index": source_idx,
                        "patient_id": patient_id,
                        "model": model_name,
                        "y_true": int(y_true),
                        "y_prob": float(y_prob),
                        "y_pred": int(y_pred),
                        "threshold": float(threshold),
                    }
                )

        if outer_fold_id % 5 == 0 or outer_fold_id == OUTER_CV_SPLITS * OUTER_CV_REPEATS:
            elapsed_min = (time.perf_counter() - start) / 60
            print(
                f"Completed {outer_fold_id}/{OUTER_CV_SPLITS * OUTER_CV_REPEATS} outer folds "
                f"for {analysis['analysis_id']} in {elapsed_min:.1f} min"
            )

    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    runtime_df = pd.DataFrame(
        [
            {
                "analysis_id": analysis["analysis_id"],
                "analysis_label": analysis["label"],
                "elapsed_seconds": time.perf_counter() - start,
            }
        ]
    )

    metrics_df.to_csv(
        no_restriction_dir / no_restriction_filename(f"{analysis['analysis_id']}_no_restriction_outer_metrics", ".csv"),
        index=False,
    )
    predictions_df.to_csv(
        no_restriction_dir / no_restriction_filename(f"{analysis['analysis_id']}_no_restriction_fold_predictions", ".csv"),
        index=False,
    )
    runtime_df.to_csv(
        no_restriction_dir / no_restriction_filename(f"{analysis['analysis_id']}_no_restriction_runtime", ".csv"),
        index=False,
    )
    return metrics_df, predictions_df, runtime_df


def collect_no_restriction_outputs(no_restriction_dir: Path, analyses: list[dict[str, object]]):
    metric_frames = []
    prediction_frames = []
    runtime_frames = []
    missing = []

    for analysis in analyses:
        metric_path = no_restriction_dir / no_restriction_filename(f"{analysis['analysis_id']}_no_restriction_outer_metrics", ".csv")
        prediction_path = no_restriction_dir / no_restriction_filename(f"{analysis['analysis_id']}_no_restriction_fold_predictions", ".csv")
        runtime_path = no_restriction_dir / no_restriction_filename(f"{analysis['analysis_id']}_no_restriction_runtime", ".csv")

        if metric_path.exists():
            metric_frames.append(pd.read_csv(metric_path))
        else:
            missing.append(metric_path.name)
        if prediction_path.exists():
            prediction_frames.append(pd.read_csv(prediction_path))
        else:
            missing.append(prediction_path.name)
        if runtime_path.exists():
            runtime_frames.append(pd.read_csv(runtime_path))
        else:
            missing.append(runtime_path.name)

    metrics_df = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    predictions_df = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    runtime_df = pd.concat(runtime_frames, ignore_index=True) if runtime_frames else pd.DataFrame()
    return metrics_df, predictions_df, runtime_df, sorted(set(missing))


def build_pooled_curve_tables(predictions_df: pd.DataFrame):
    roc_rows = []
    pr_rows = []
    for (analysis_id, analysis_label, model_name), group in predictions_df.groupby(
        ["analysis_id", "analysis_label", "model"],
        sort=False,
    ):
        y_true = group["y_true"].to_numpy()
        y_prob = group["y_prob"].to_numpy()
        if len(np.unique(y_true)) < 2:
            continue

        fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
        pooled_auc = roc_auc_score(y_true, y_prob)
        for idx, (fpr_i, tpr_i) in enumerate(zip(fpr, tpr)):
            roc_rows.append(
                {
                    "analysis_id": analysis_id,
                    "analysis_label": analysis_label,
                    "model": model_name,
                    "point_index": idx,
                    "fpr": fpr_i,
                    "tpr": tpr_i,
                    "threshold": roc_thresholds[idx] if idx < len(roc_thresholds) else np.nan,
                    "pooled_auc": pooled_auc,
                }
            )

        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_prob)
        pooled_prauc = average_precision_score(y_true, y_prob)
        for idx, (precision_i, recall_i) in enumerate(zip(precision, recall)):
            pr_rows.append(
                {
                    "analysis_id": analysis_id,
                    "analysis_label": analysis_label,
                    "model": model_name,
                    "point_index": idx,
                    "precision": precision_i,
                    "recall": recall_i,
                    "threshold": pr_thresholds[idx] if idx < len(pr_thresholds) else np.nan,
                    "pooled_prauc": pooled_prauc,
                }
            )

    return pd.DataFrame(roc_rows), pd.DataFrame(pr_rows)


def plot_pooled_model_curves(roc_df: pd.DataFrame, pr_df: pd.DataFrame, no_restriction_dir: Path) -> None:
    model_order = [
        "Logistic Regression (L2)",
        "Elastic Net",
        "Random Forest",
        "XGBoost",
        "CatBoost",
    ]

    for analysis_id, analysis_roc in roc_df.groupby("analysis_id", sort=False):
        analysis_pr = pr_df[pr_df["analysis_id"] == analysis_id]
        analysis_label = analysis_roc["analysis_label"].iloc[0]

        fig, ax = plt.subplots(figsize=(7, 6))
        for model_name in model_order:
            model_df = analysis_roc[analysis_roc["model"] == model_name]
            if model_df.empty:
                continue
            auc_value = model_df["pooled_auc"].iloc[0]
            ax.plot(model_df["fpr"], model_df["tpr"], label=f"{model_name} (AUROC={auc_value:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.set_title(f"No-Restriction Pooled ROC\n{analysis_label}")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(no_restriction_dir / no_restriction_filename(f"{analysis_id}_no_restriction_pooled_roc", ".png"), dpi=300)
        plt.savefig(no_restriction_dir / no_restriction_filename(f"{analysis_id}_no_restriction_pooled_roc", ".pdf"), dpi=300)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 6))
        for model_name in model_order:
            model_df = analysis_pr[analysis_pr["model"] == model_name]
            if model_df.empty:
                continue
            prauc_value = model_df["pooled_prauc"].iloc[0]
            ax.plot(model_df["recall"], model_df["precision"], label=f"{model_name} (PR-AUC={prauc_value:.3f})")
        ax.set_title(f"No-Restriction Pooled PR Curve\n{analysis_label}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(no_restriction_dir / no_restriction_filename(f"{analysis_id}_no_restriction_pooled_pr", ".png"), dpi=300)
        plt.savefig(no_restriction_dir / no_restriction_filename(f"{analysis_id}_no_restriction_pooled_pr", ".pdf"), dpi=300)
        plt.close(fig)


def compile_no_restriction_outputs(no_restriction_dir: Path, analyses: list[dict[str, object]]) -> bool:
    metrics_df, predictions_df, runtime_df, missing = collect_no_restriction_outputs(no_restriction_dir, analyses)
    if missing:
        print("Cannot compile no-restriction outputs yet; missing files:")
        for item in missing:
            print(f"  - {item}")
        return False

    summary_df = summarize_outer_metrics(metrics_df)
    roc_df, pr_df = build_pooled_curve_tables(predictions_df)
    plot_pooled_model_curves(roc_df, pr_df, no_restriction_dir)

    summary_df.to_csv(no_restriction_dir / no_restriction_filename("no_restriction_summary", ".csv"), index=False)
    metrics_df.to_csv(no_restriction_dir / no_restriction_filename("no_restriction_all_outer_metrics", ".csv"), index=False)
    predictions_df.to_csv(no_restriction_dir / no_restriction_filename("no_restriction_all_fold_predictions", ".csv"), index=False)
    roc_df.to_csv(no_restriction_dir / no_restriction_filename("no_restriction_pooled_roc_curve_points", ".csv"), index=False)
    pr_df.to_csv(no_restriction_dir / no_restriction_filename("no_restriction_pooled_pr_curve_points", ".csv"), index=False)
    runtime_df.to_csv(no_restriction_dir / no_restriction_filename("no_restriction_runtime", ".csv"), index=False)

    workbook_path = no_restriction_dir / no_restriction_filename("no_restriction_results", ".xlsx")
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Performance_Summary", index=False)
        metrics_df.to_excel(writer, sheet_name="Outer_Fold_Metrics", index=False)
        predictions_df.to_excel(writer, sheet_name="Fold_Predictions", index=False)
        roc_df.to_excel(writer, sheet_name="Pooled_ROC_Points", index=False)
        pr_df.to_excel(writer, sheet_name="Pooled_PR_Points", index=False)
        runtime_df.to_excel(writer, sheet_name="Runtime", index=False)

    explanation = f"""# No-Restriction Updates

This folder contains the lightweight no-restriction update requested on {NO_RESTRICTION_DATE_TAG}.

The original restricted-feature nested-selection results in the parent folder were left unchanged. This branch reruns only the outer-CV model evaluation using each analysis set's full feature matrix:

- full cohort, full feature set
- full cohort, fixed 6-feature panel
- GCS<15 cohort, full feature set
- GCS<15 cohort, fixed 6-feature panel

For each analysis, the script uses the same 5 x 10 repeated stratified outer CV split, fits IterativeImputer on the outer training fold only, trains all 5 classifiers, and evaluates on the untouched outer test fold. No inner bootstrap feature selection is rerun in this branch.

The saved fold-level predictions support pooled out-of-fold ROC and PR curves comparing models.
"""
    (no_restriction_dir / no_restriction_filename("no_restriction_pipeline_explanation", ".md")).write_text(explanation)

    print(f"Compiled no-restriction outputs in {no_restriction_dir}")
    return True


def run_no_restriction_workflow(selected_analyses: list[dict[str, object]], all_analyses: list[dict[str, object]], no_restriction_dir: Path, skip_existing: bool = False) -> None:
    for analysis in selected_analyses:
        if skip_existing and all(path.exists() for path in expected_no_restriction_files(no_restriction_dir, analysis["analysis_id"])):
            print(f"Skipping no-restriction {analysis['analysis_id']} because expected files already exist.")
            continue
        evaluate_no_restriction_analysis(analysis, no_restriction_dir)

    compile_no_restriction_outputs(no_restriction_dir, all_analyses)


def run_analysis(analysis: dict[str, object], output_dir: Path):
    X = analysis["X"]
    y = analysis["y"]
    outer_cv = RepeatedStratifiedKFold(
        n_splits=OUTER_CV_SPLITS,
        n_repeats=OUTER_CV_REPEATS,
        random_state=BASE_SEED,
    )

    all_bootstrap_rows = []
    fold_selection_rows = []
    outer_metric_rows = []
    start = time.perf_counter()

    print(f"\n=== Bootstrap within CV with nested selection | {analysis['label']} ===")
    for outer_fold_id, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        repeat_num = (outer_fold_id - 1) // OUTER_CV_SPLITS + 1
        fold_num = (outer_fold_id - 1) % OUTER_CV_SPLITS + 1

        X_train_raw = X.iloc[train_idx].reset_index(drop=True)
        X_test_raw = X.iloc[test_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        y_test = y.iloc[test_idx].reset_index(drop=True)

        bootstrap_rows = []
        sample_size = bootstrap_sample_size(len(X_train_raw))
        for bootstrap_id in range(INNER_BOOTSTRAPS):
            boot_idx = resample(
                range(len(X_train_raw)),
                n_samples=sample_size,
                replace=True,
                stratify=y_train,
                random_state=BASE_SEED + outer_fold_id * 1000 + bootstrap_id,
            )
            X_boot_raw = X_train_raw.iloc[boot_idx].reset_index(drop=True)
            y_boot = y_train.iloc[boot_idx].reset_index(drop=True)
            X_boot_imp, _ = fit_iterative_imputer(X_boot_raw, X_test_raw.iloc[:1].copy())
            bootstrap_selection_df = run_stability_selection_on_bootstrap(
                X_boot_imp,
                y_boot,
                BASE_SEED + outer_fold_id * 1000 + bootstrap_id,
            )
            bootstrap_selection_df["analysis_id"] = analysis["analysis_id"]
            bootstrap_selection_df["analysis_label"] = analysis["label"]
            bootstrap_selection_df["repeat"] = repeat_num
            bootstrap_selection_df["fold"] = fold_num
            bootstrap_selection_df["outer_fold_id"] = outer_fold_id
            bootstrap_selection_df["inner_bootstrap_id"] = bootstrap_id + 1
            bootstrap_rows.append(bootstrap_selection_df)

        fold_selection_df = aggregate_fold_selection(
            bootstrap_rows,
            analysis["analysis_id"],
            analysis["label"],
            repeat_num,
            fold_num,
            outer_fold_id,
        )
        fold_metrics_df = evaluate_thresholded_feature_sets(
            X_train_raw,
            X_test_raw,
            y_train,
            y_test,
            fold_selection_df,
            analysis["analysis_id"],
            analysis["label"],
            repeat_num,
            fold_num,
            outer_fold_id,
        )

        all_bootstrap_rows.append(pd.concat(bootstrap_rows, ignore_index=True))
        fold_selection_rows.append(fold_selection_df)
        outer_metric_rows.append(fold_metrics_df)

        if outer_fold_id % 5 == 0 or outer_fold_id == OUTER_CV_SPLITS * OUTER_CV_REPEATS:
            elapsed_min = (time.perf_counter() - start) / 60
            print(
                f"Completed {outer_fold_id}/{OUTER_CV_SPLITS * OUTER_CV_REPEATS} outer folds "
                f"for {analysis['analysis_id']} in {elapsed_min:.1f} min"
            )

    bootstrap_df = pd.concat(all_bootstrap_rows, ignore_index=True)
    fold_selection_df = pd.concat(fold_selection_rows, ignore_index=True)
    outer_metrics_df = pd.concat(outer_metric_rows, ignore_index=True)
    feature_frequency_df = summarize_feature_frequencies(fold_selection_df)
    runtime_df = pd.DataFrame(
        [
            {
                "analysis_id": analysis["analysis_id"],
                "analysis_label": analysis["label"],
                "elapsed_seconds": time.perf_counter() - start,
            }
        ]
    )

    bootstrap_df.to_csv(output_dir / dated_filename(f"{analysis['analysis_id']}_inner_bootstrap_selection", ".csv"), index=False)
    fold_selection_df.to_csv(output_dir / dated_filename(f"{analysis['analysis_id']}_fold_feature_agreement", ".csv"), index=False)
    outer_metrics_df.to_csv(output_dir / dated_filename(f"{analysis['analysis_id']}_outer_metrics", ".csv"), index=False)
    feature_frequency_df.to_csv(output_dir / dated_filename(f"{analysis['analysis_id']}_feature_frequency_summary", ".csv"), index=False)
    runtime_df.to_csv(output_dir / dated_filename(f"{analysis['analysis_id']}_runtime", ".csv"), index=False)

    return bootstrap_df, fold_selection_df, outer_metrics_df, feature_frequency_df, runtime_df


def collect_existing_outputs(output_dir: Path, analyses: list[dict[str, object]]):
    outer_frames = []
    fold_selection_frames = []
    frequency_frames = []
    runtime_frames = []
    missing = []

    for analysis in analyses:
        outer_path = output_dir / dated_filename(f"{analysis['analysis_id']}_outer_metrics", ".csv")
        fold_path = output_dir / dated_filename(f"{analysis['analysis_id']}_fold_feature_agreement", ".csv")
        freq_path = output_dir / dated_filename(f"{analysis['analysis_id']}_feature_frequency_summary", ".csv")
        runtime_path = output_dir / dated_filename(f"{analysis['analysis_id']}_runtime", ".csv")
        bootstrap_path = output_dir / dated_filename(f"{analysis['analysis_id']}_inner_bootstrap_selection", ".csv")

        if outer_path.exists():
            outer_frames.append(pd.read_csv(outer_path))
        else:
            missing.append(outer_path.name)
        if fold_path.exists():
            fold_selection_frames.append(pd.read_csv(fold_path))
        else:
            missing.append(fold_path.name)
        if freq_path.exists():
            frequency_frames.append(pd.read_csv(freq_path))
        else:
            missing.append(freq_path.name)
        if runtime_path.exists():
            runtime_frames.append(pd.read_csv(runtime_path))
        else:
            missing.append(runtime_path.name)
        if not bootstrap_path.exists():
            missing.append(bootstrap_path.name)

    outer_df = pd.concat(outer_frames, ignore_index=True) if outer_frames else pd.DataFrame()
    fold_df = pd.concat(fold_selection_frames, ignore_index=True) if fold_selection_frames else pd.DataFrame()
    freq_df = pd.concat(frequency_frames, ignore_index=True) if frequency_frames else pd.DataFrame()
    runtime_df = pd.concat(runtime_frames, ignore_index=True) if runtime_frames else pd.DataFrame()
    return outer_df, fold_df, freq_df, runtime_df, sorted(set(missing))


def export_workbook(output_dir: Path, summary_df: pd.DataFrame, outer_df: pd.DataFrame, fold_df: pd.DataFrame, freq_df: pd.DataFrame, runtime_df: pd.DataFrame) -> None:
    workbook_path = output_dir / dated_filename("bootstrap_within_cv_selection", ".xlsx")
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Performance_Summary", index=False)
        outer_df.to_excel(writer, sheet_name="Outer_Fold_Metrics", index=False)
        fold_df.to_excel(writer, sheet_name="Fold_Agreement", index=False)
        freq_df.to_excel(writer, sheet_name="Feature_Frequency", index=False)
        runtime_df.to_excel(writer, sheet_name="Runtime", index=False)

        for analysis_id, group in outer_df.groupby("analysis_id", sort=False):
            group.to_excel(writer, sheet_name=f"{analysis_id[:22]}_metrics"[:31], index=False)
        for analysis_id, group in fold_df.groupby("analysis_id", sort=False):
            group.to_excel(writer, sheet_name=f"{analysis_id[:19]}_agree"[:31], index=False)


def compile_outputs(output_dir: Path, analyses: list[dict[str, object]]) -> bool:
    outer_df, fold_df, freq_df, runtime_df, missing = collect_existing_outputs(output_dir, analyses)
    if missing:
        print("Cannot compile final outputs yet; missing files:")
        for item in missing:
            print(f"  - {item}")
        return False

    summary_df = summarize_outer_metrics(outer_df)
    summary_df.to_csv(output_dir / dated_filename("bootstrap_within_cv_selection_summary", ".csv"), index=False)
    outer_df.to_csv(output_dir / dated_filename("bootstrap_within_cv_selection_all_outer_metrics", ".csv"), index=False)
    fold_df.to_csv(output_dir / dated_filename("bootstrap_within_cv_selection_all_fold_agreement", ".csv"), index=False)
    freq_df.to_csv(output_dir / dated_filename("bootstrap_within_cv_selection_all_feature_frequency", ".csv"), index=False)
    runtime_df.to_csv(output_dir / dated_filename("bootstrap_within_cv_selection_runtime", ".csv"), index=False)
    export_workbook(output_dir, summary_df, outer_df, fold_df, freq_df, runtime_df)
    print(f"Compiled outputs in {output_dir}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--analysis-id",
        action="append",
        default=[],
        help="Specific analysis_id to run. Repeat flag to run multiple analyses.",
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Compile final outputs from existing per-analysis files only.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip analyses whose expected output files already exist.",
    )
    parser.add_argument(
        "--no-restriction-only",
        action="store_true",
        help="Run only the lightweight all-features/no-restriction outer-CV evaluation.",
    )
    parser.add_argument(
        "--compile-no-restriction-only",
        action="store_true",
        help="Compile no-restriction outputs and rebuild pooled ROC/PR curves from existing files.",
    )
    args = parser.parse_args()

    output_dir = ensure_output_dir()
    no_restriction_dir = ensure_no_restriction_output_dir(output_dir)
    analyses = build_analysis_sets()
    analyses_by_id = {analysis["analysis_id"]: analysis for analysis in analyses}
    selected_analyses = analyses
    if args.analysis_id:
        selected_analyses = [analyses_by_id[analysis_id] for analysis_id in args.analysis_id]

    if args.compile_no_restriction_only:
        compile_no_restriction_outputs(no_restriction_dir, analyses)
        return

    if args.no_restriction_only:
        run_no_restriction_workflow(
            selected_analyses,
            analyses,
            no_restriction_dir,
            skip_existing=args.skip_existing,
        )
        return

    manifest = {
        "date_tag": DATE_TAG,
        "output_dir": str(output_dir),
        "analyses": [
            {
                "analysis_id": analysis["analysis_id"],
                "label": analysis["label"],
                "source_file": analysis["source_file"],
                "n_patients": int(len(analysis["y"])),
                "n_features": int(analysis["X"].shape[1]),
                "feature_names": analysis["X"].columns.tolist(),
            }
            for analysis in analyses
        ],
        "bootstrap_within_cv": {
            "outer_cv_splits": OUTER_CV_SPLITS,
            "outer_cv_repeats": OUTER_CV_REPEATS,
            "inner_bootstraps": INNER_BOOTSTRAPS,
            "bootstrap_fraction": BOOTSTRAP_FRACTION,
            "selection_threshold": SELECTION_THRESHOLD,
            "agreement_levels": AGREEMENT_LEVELS,
            "target_sensitivity": TARGET_SENSITIVITY,
        },
    }
    (output_dir / dated_filename("bootstrap_within_cv_selection_manifest", ".json")).write_text(json.dumps(manifest, indent=2))
    write_pipeline_explanation(output_dir)

    if args.compile_only:
        compile_outputs(output_dir, analyses)
        return

    print("=" * 80)
    print("BOOTSTRAP WITHIN CV WITH NESTED SELECTION")
    print("=" * 80)
    print(f"Output directory: {output_dir}")

    for analysis in selected_analyses:
        if args.skip_existing and all(path.exists() for path in expected_output_files(output_dir, analysis["analysis_id"])):
            print(f"Skipping {analysis['analysis_id']} because expected output files already exist.")
            continue
        run_analysis(analysis, output_dir)

    compile_outputs(output_dir, analyses)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Shared leak-free evaluation helpers for the trauma mortality analyses."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATE_TAG = datetime.now().strftime("%Y%m%d")


def data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data"


def get_output_dir(base_dir: Path | None = None) -> Path:
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs" / f"analysis_{DATE_TAG}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def dated_filename(stem: str, suffix: str) -> str:
    return f"{stem}_{DATE_TAG}{suffix}"


def load_dataset(filename: str | Path, drop_rts: bool = False):
    path = Path(filename)
    if not path.is_absolute():
        path = data_dir() / path
    raw_df = pd.read_csv(path, header=0)
    patient_ids = raw_df.iloc[:, 0].copy()
    df = raw_df.iloc[:, 1:].copy()
    df = df.map(lambda x: pd.to_numeric(str(x).replace("*", ""), errors="coerce"))
    if drop_rts:
        rts_cols = [col for col in df.columns if col.lower() == "rts"]
        df = df.drop(columns=rts_cols, errors="ignore")
    X_raw = df.iloc[:, :-1]
    y = df.iloc[:, -1].astype(int)
    return patient_ids, X_raw, y, raw_df


def get_default_classifiers(seed: int = 42):
    return {
        "Logistic Regression (L2)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=seed, solver="lbfgs")),
        ]),
        "Elastic Net": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(penalty="elasticnet", l1_ratio=0.5, C=1.0, solver="saga", max_iter=2000, random_state=seed)),
        ]),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=3, min_samples_split=6, random_state=seed, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, min_child_weight=3, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=seed, eval_metric="logloss"),
        "CatBoost": CatBoostClassifier(iterations=200, depth=4, learning_rate=0.05, l2_leaf_reg=3, random_state=seed, verbose=0, thread_count=-1),
    }


def get_balanced_classifiers(seed: int = 42):
    classifiers = get_default_classifiers(seed)
    classifiers["Logistic Regression (L2)"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=seed, solver="lbfgs", class_weight="balanced")),
    ])
    classifiers["Elastic Net"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="elasticnet", l1_ratio=0.5, C=1.0, solver="saga", max_iter=2000, random_state=seed, class_weight="balanced")),
    ])
    return classifiers


def _fit_predict_proba(model, X_train, y_train, X_test):
    fitted = clone(model)
    fitted.fit(X_train, y_train)
    if hasattr(fitted, "predict_proba"):
        return fitted.predict_proba(X_test)[:, 1]
    if hasattr(fitted, "decision_function"):
        return fitted.decision_function(X_test)
    return fitted.predict(X_test)


def evaluate_holdout_runs(X_raw, y, patient_ids, classifiers, n_runs=10, holdout_size=10, target_sensitivity=0.90):
    rows = []
    for run in range(1, n_runs + 1):
        X_train_raw, X_test_raw, y_train, y_test, ids_train, ids_test = train_test_split(
            X_raw,
            y,
            patient_ids,
            test_size=holdout_size,
            random_state=42 + run,
            stratify=y,
        )
        imputer = IterativeImputer(max_iter=5, random_state=42 + run)
        X_train = pd.DataFrame(imputer.fit_transform(X_train_raw), columns=X_raw.columns, index=X_train_raw.index)
        X_test = pd.DataFrame(imputer.transform(X_test_raw), columns=X_raw.columns, index=X_test_raw.index)
        for model_name, model in classifiers.items():
            probs = _fit_predict_proba(model, X_train, y_train, X_test)
            preds = (probs >= 0.5).astype(int)
            auc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else np.nan
            prauc = average_precision_score(y_test, probs) if len(np.unique(y_test)) > 1 else np.nan
            misclassified = [str(pid) for pid, pred, true in zip(ids_test, preds, y_test) if int(pred) != int(true)]
            rows.append({
                "Run": run,
                "Model": model_name,
                "Test_Size": len(y_test),
                "Test_Survivors": int((y_test == 0).sum()),
                "Test_Deceased": int((y_test == 1).sum()),
                "Test_Patient_IDs": ",".join(map(str, ids_test.tolist())),
                "Accuracy": float(np.mean(preds == y_test)),
                "AUC": float(auc) if not np.isnan(auc) else np.nan,
                "PRAUC": float(prauc) if not np.isnan(prauc) else np.nan,
                "Correct": int(np.sum(preds == y_test)),
                "Misclassified": len(misclassified),
                "Misclassified_IDs": ",".join(misclassified),
            })
    return pd.DataFrame(rows)


def get_cv_auc_average_over_models(X, y, classifiers, seed, n_folds=5, imputer_kind="median"):
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    model_aucs = []
    for model in classifiers.values():
        fold_aucs = []
        for train_idx, test_idx in cv.split(X, y):
            X_train_raw = X.iloc[train_idx]
            X_test_raw = X.iloc[test_idx]
            y_train = y[train_idx]
            y_test = y[test_idx]
            if imputer_kind == "median":
                imputer = SimpleImputer(strategy="median")
            else:
                imputer = IterativeImputer(max_iter=5, random_state=seed)
            X_train = pd.DataFrame(imputer.fit_transform(X_train_raw), columns=X.columns, index=X_train_raw.index)
            X_test = pd.DataFrame(imputer.transform(X_test_raw), columns=X.columns, index=X_test_raw.index)
            probs = _fit_predict_proba(model, X_train, y_train, X_test)
            if len(np.unique(y_test)) > 1:
                fold_aucs.append(roc_auc_score(y_test, probs))
        if fold_aucs:
            model_aucs.append(np.mean(fold_aucs))
    return float(np.mean(model_aucs)) if model_aucs else np.nan

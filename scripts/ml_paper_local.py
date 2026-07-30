#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ML Paper - Local Version
Converted from Google Colab to run locally
"""

# %%
"""Module Imports"""

import pandas as pd
import numpy as np
from pathlib import Path
import openpyxl
# import miceforest as mf  # Imported later in try/except block


from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from catboost import CatBoostClassifier
from openpyxl.styles import PatternFill

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# %%
"""Preprocessing with MICE"""

# ===== MODIFY THIS PATH TO YOUR DATA FILE =====
#filename = "7.24.25 BME and Clinical for ML trauma prediction study - 10_features_36ppl.csv"  # Change this to your actual file path

filename = DATA_DIR / "1.19.26 BME and Clinical - 6 Features.csv"  # 6 selected features (gcs, ptt, ddimer, ISS, clotting rate, fibrinogen)
# ===============================================

raw_df = pd.read_csv(filename, header=0)

# PRESERVE PATIENT IDs for later use
patient_ids_full = raw_df.iloc[:, 0].copy()  # First column: Patient Identifier

df = raw_df.iloc[:, 1:]
print("Shape:", df.shape)

# --- Clean and convert values ---
df = df.applymap(lambda x: pd.to_numeric(str(x).replace('*', ''), errors='coerce'))
missing_mask = df.isna()

df_imputed_rounded = df

# Try MICE imputation, fall back to sklearn if miceforest has issues
try:
    import miceforest as mf
    # --- Create MICEKernel and perform imputation ---
    kernel = mf.ImputationKernel(
        data=df,
        random_state=42,
        save_all_iterations_data=True
    )
    # Perform the imputation
    kernel.mice(5)  # 5 iterations
    # Extract the completed dataset
    df_imputed = kernel.complete_data(dataset=0)
    df_imputed_rounded = df_imputed.round(3)
    print("✅ Using miceforest for imputation")
except Exception as e:
    print(f"⚠️  miceforest unavailable ({str(e)[:50]}...), using sklearn IterativeImputer instead")
    # Fallback to sklearn's IterativeImputer
    from sklearn.experimental import enable_iterative_imputer
    from sklearn.impute import IterativeImputer
    imputer = IterativeImputer(max_iter=5, random_state=42)
    df_imputed = pd.DataFrame(
        imputer.fit_transform(df),
        columns=df.columns,
        index=df.index
    )
    df_imputed_rounded = df_imputed.round(3)
    print("✅ Using sklearn IterativeImputer for imputation")

# --- Export to Excel and highlight imputed cells ---
output_path = "imputed_data_highlighted_miceforest.xlsx"
df_imputed_rounded.to_excel(output_path, index=False)

# Highlight imputed cells in yellow
wb = openpyxl.load_workbook(output_path)
ws = wb.active
fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")

for row in range(missing_mask.shape[0]):
    for col in range(missing_mask.shape[1]):
        if missing_mask.iloc[row, col]:
            ws.cell(row=row + 2, column=col + 1).fill = fill  # +2 for header and 1-indexed Excel

wb.save(output_path)
print(f"Imputed Excel saved to: {output_path}")

# --- Step 5: Run CatBoost feature removal experiment ---
# Assume last column is the target variable
X = df_imputed_rounded.iloc[:, :-1]
y = df_imputed_rounded.iloc[:, -1]

results = []

for num_features in range(X.shape[1], 0, -1):
    X_subset = X.iloc[:, :num_features]  # keep first num_features

    X_train, X_test, y_train, y_test = train_test_split(
        X_subset, y, test_size=0.2, random_state=42
    )

    model = CatBoostClassifier(verbose=0, iterations=200, random_seed=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    results.append([num_features, acc])

# --- Step 6: Export accuracy vs number of features ---
results_df = pd.DataFrame(results, columns=["Number_of_Features", "Accuracy"])
results_path = "feature_accuracy_vs_features.xlsx"
results_df.to_excel(results_path, index=False)
print(f"Feature accuracy results saved to: {results_path}")

print(results_df)

# %%
"""KDE Plots"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set global font size and color
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['text.color'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['figure.titlesize'] = 16

# Define custom colors
purple = '#800080'   # Dark Purple
teal = '#008080'     # Dark Teal
gold = '#FFD700'     # Gold
orange_red = '#FF4500' # Orange-Red
lime_green = '#32CD32' # Lime Green

# Create a custom palette for matplotlib and seaborn
# Using 5 colors as there are 5 classifiers, ensuring purple and teal are prominent
my_palette = [purple, teal, gold, orange_red, lime_green]

# Apply to matplotlib's default color cycle
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=my_palette)

# Apply to seaborn
sns.set_palette(my_palette)

# -------------------------
# Inputs you must define
# -------------------------
df = df.copy()                  # your dataframe
label_col = "Mortality"         # 0 = Survived, 1 = Deceased (adjust if needed)

# features = df[df.columns[:-1]].columns.tolist()
features = [
    "Injury Severity Score (ISS)",
    #"Maximum Stiffness (Pa)",
    "Clotting Rate (Pa/s)",
    "Ddimer Conc (ug/mL)",
    "Fibrinogen (mg/mL)",
    #"Velocity Index (RU)",
    #"ptt",
    #"sbp",
    #"dbp",
    #"gcs",
]

# -------------------------
# Plot config
# -------------------------
sns.set_style("white")
n_cols = 4
n_rows = int(np.ceil(len(features) / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
axes = axes.flatten()

# -------------------------
# KDE plots
# -------------------------
for i, feature in enumerate(features):
    ax = axes[i]

    surv = df[df[label_col] == 0][feature].dropna()
    dead = df[df[label_col] == 1][feature].dropna()

    if len(surv) > 1:
        sns.kdeplot(
            surv,
            ax=ax,
            fill=True,
            alpha=0.6,
            linewidth=1.5,
            label="Survived",
            color=teal # Explicitly set color for Survived
        )

    if len(dead) > 1:
        sns.kdeplot(
            dead,
            ax=ax,
            fill=True,
            alpha=0.6,
            linewidth=1.5,
            label="Deceased",
            color=purple # Explicitly set color for Deceased
        )

    ax.set_title(feature, fontsize=14, color='black')
    ax.set_ylabel("Density", fontsize=12, color='black')
    ax.set_xlabel(feature, fontsize=12, color='black') # Added xlabel
    ax.legend(fontsize=10, labelcolor='black') # labelcolor is preferred for legend text color
    ax.tick_params(axis='x', colors='black', labelsize=10)
    ax.tick_params(axis='y', colors='black', labelsize=10)

# -------------------------
# Cleanup empty subplots
# -------------------------
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.show()

# %%
"""ROC"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, confusion_matrix, accuracy_score,
    classification_report
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier

# Import XGBoost
from xgboost import XGBClassifier

df = df_imputed_rounded
# === DATA SETUP ===
# Use full dataset for cross-validation (no separate holdout)
# For holdout validation, use validation_analysis.py (multiple runs with different random holdouts)
X = df.iloc[:, :-1]
Y = df.iloc[:, -1]

feature_names = X.columns

print("\n" + "="*60)
print("DATASET COMPOSITION (n=63)")
print("="*60)
survivors = (Y == 0).sum()
deceased = (Y == 1).sum()
print(f"Survivors (Class 0): {survivors}/63 ({survivors/63*100:.1f}%)")
print(f"Deceased (Class 1):  {deceased}/63 ({deceased/63*100:.1f}%)")
print(f"Class balance: {survivors}:{deceased}")
print("="*60 + "\n")

# === CLASSIFIERS ===
classifiers = {
    "Logistic Regression (L2)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            penalty='l2', 
            C=1.0,              # Ridge regularization strength
            max_iter=1000, 
            random_state=42,
            solver='lbfgs'
        ))
    ]),
    "Elastic Net": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            penalty='elasticnet',
            l1_ratio=0.5,       # Balance between L1 and L2
            C=1.0,              # Regularization strength
            solver='saga',      # Required for elasticnet
            max_iter=2000,
            random_state=42
        ))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,       # More trees = better, limited overfitting
        max_depth=5,            # Conservative depth
        min_samples_leaf=3,     # Prevent overfitting in small samples
        min_samples_split=6,    # At least 6 samples to split
        random_state=42, 
        n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=3,            # Conservative depth for n=63
        learning_rate=0.05,     # Slow learning to prevent overfitting
        min_child_weight=3,     # Minimum sum of instance weight in child
        subsample=0.8,          # Bootstrap 80% of samples
        colsample_bytree=0.8,   # Use 80% of features per tree
        reg_alpha=0.1,          # L1 regularization
        reg_lambda=1.0,         # L2 regularization
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    ),
    "CatBoost": CatBoostClassifier(
        iterations=200,
        depth=4,                # Conservative depth
        learning_rate=0.05,     # Slow learning
        l2_leaf_reg=3,          # L2 regularization on leaf values
        random_state=42, 
        verbose=0, 
        thread_count=-1
    )
}

# === CV SETUP ===
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
results = {}

# === ROC and PR Curve Setup (side-by-side subplots) ===
fig, (plt_ROC, plt_PRAUC) = plt.subplots(1, 2, figsize=(16, 8))

# ROC subplot
plt_ROC.set_title(
    "ROC Curve Comparison (Repeated 5-Fold CV, pooled OOF)",
    fontsize=14,
    color="black"
)

# PR-AUC subplot
plt_PRAUC.set_title(
    "PR Curve Comparison (Repeated 5-Fold CV, pooled OOF)",
    fontsize=14,
    color="black"
)


roc_data = {}
pr_data = {}
metrics_rows = []

for name, clf in classifiers.items():
    # Models already in pipelines don't need wrapping
    if name in ["Logistic Regression (L2)", "Elastic Net"]:
        pipeline = clf  # Already a pipeline
    else:
        # Wrap tree-based models (don't need scaling, but keep consistent structure)
        pipeline = clf

    # F1-score (this is already fold-wise averaged by sklearn; fine to keep)
    f1_scores = cross_val_score(pipeline, X, Y, cv=cv, scoring="f1", n_jobs=-1)
    f1_mean = f1_scores.mean()

    # === Manual CV loop to get smooth ROC/PR curves (pooled OOF) AND fold-wise metrics ===
    y_true_all = []
    y_prob_all = []

    # Track metrics per-fold (50 total), then average within repeats (10 total)
    auc_per_fold_all = []
    prauc_per_fold_all = []
    precision_per_fold_all = []
    recall_per_fold_all = []
    specificity_per_fold_all = []
    f1_per_fold_all = []
    thresholds_per_fold_all = []

    # ADDED: publishable threshold rule target (keep your current intent)
    target_sensitivity = 0.90

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, Y)):
        X_train = X.iloc[train_idx]
        y_train = Y.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_test = Y.iloc[test_idx]

        pipeline.fit(X_train, y_train)

        # Predict probabilities/scores on TEST (OOF predictions)
        try:
            probs_test = pipeline.predict_proba(X_test)[:, 1]
        except:
            probs_test = pipeline.decision_function(X_test)

        # ----------------------------
        # CHANGED (publishability):
        # Threshold is now selected USING TRAINING DATA ONLY (no tuning on pooled OOF eval set).
        # ----------------------------
        try:
            try:
                probs_train = pipeline.predict_proba(X_train)[:, 1]
            except:
                probs_train = pipeline.decision_function(X_train)

            # If y_train has both classes, compute ROC on TRAIN to pick threshold
            if len(np.unique(y_train)) == 2:
                fpr_tr, tpr_tr, thr_tr = roc_curve(y_train, probs_train)

                valid_tr = np.where(tpr_tr >= target_sensitivity)[0]
                if len(valid_tr) == 0:
                    best_idx_tr = np.argmax(tpr_tr)  # fallback: maximize sensitivity on train
                else:
                    best_idx_tr = valid_tr[np.argmin(fpr_tr[valid_tr])]  # minimize FPR among valid

                # NOTE: roc_curve returns thresholds aligned with tpr/fpr
                best_threshold = thr_tr[best_idx_tr]
            else:
                # Rare edge case: only one class in training fold
                best_threshold = 0.5

        except Exception:
            # Extra safety fallback
            best_threshold = 0.5

        # Evaluate thresholded metrics on TEST fold only (publishable)
        preds_test = (probs_test >= best_threshold).astype(int)

        # Fold F1 at chosen threshold
        f1_fold = f1_score(y_test, preds_test)
        f1_per_fold_all.append(f1_fold)

        # Fold AUROC
        try:
            auc_fold = roc_auc_score(y_test, probs_test)
            auc_per_fold_all.append(auc_fold)
        except ValueError:
            auc_per_fold_all.append(np.nan)

        # Fold PR-AUC (average precision) on test fold
        try:
            prauc_fold = average_precision_score(y_test, probs_test)
            prauc_per_fold_all.append(prauc_fold)
        except ValueError:
            prauc_per_fold_all.append(np.nan)

        # Fold confusion-matrix-derived metrics on test fold
        cm = confusion_matrix(y_test, preds_test, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        precision_fold = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall_fold = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity_fold = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        precision_per_fold_all.append(precision_fold)
        recall_per_fold_all.append(recall_fold)
        specificity_per_fold_all.append(specificity_fold)
        thresholds_per_fold_all.append(best_threshold)

        # Keep pooled OOF arrays for plotting pooled ROC/PR curves (unchanged intent)
        y_prob_all.extend(probs_test)
        y_true_all.extend(y_test)

    y_prob_all = np.array(y_prob_all)
    y_true_all = np.array(y_true_all)

    # ----------------------------
    # CONVERT 50 FOLD METRICS TO 10 REPEAT AVERAGES
    # RepeatedStratifiedKFold: 5 folds × 10 repeats = 50 total folds
    # Group into repeats and average the 5 folds within each repeat
    # ----------------------------
    n_splits = 5  # number of folds per repeat
    n_repeats = 10  # number of repeats
    
    auc_per_repeat = []
    prauc_per_repeat = []
    precision_per_repeat = []
    recall_per_repeat = []
    specificity_per_repeat = []
    f1_per_repeat = []
    thresholds_per_repeat = []
    
    for repeat_num in range(n_repeats):
        start_idx = repeat_num * n_splits
        end_idx = start_idx + n_splits
        
        # Average the 5 folds within this repeat
        auc_per_repeat.append(np.nanmean(auc_per_fold_all[start_idx:end_idx]))
        prauc_per_repeat.append(np.nanmean(prauc_per_fold_all[start_idx:end_idx]))
        precision_per_repeat.append(np.nanmean(precision_per_fold_all[start_idx:end_idx]))
        recall_per_repeat.append(np.nanmean(recall_per_fold_all[start_idx:end_idx]))
        specificity_per_repeat.append(np.nanmean(specificity_per_fold_all[start_idx:end_idx]))
        f1_per_repeat.append(np.nanmean(f1_per_fold_all[start_idx:end_idx]))
        thresholds_per_repeat.append(np.nanmean(thresholds_per_fold_all[start_idx:end_idx]))

    # ----------------------------
    # POOLED OOF ROC/PR CURVES (OK for visualization; label as pooled OOF)
    # ----------------------------
    fpr, tpr, thresholds = roc_curve(y_true_all, y_prob_all)
    auc_score = roc_auc_score(y_true_all, y_prob_all)
    plt_ROC.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.2f})")

    thresholds_padded = np.pad(thresholds, (0, len(fpr) - len(thresholds)), constant_values=np.nan)
    roc_df = pd.DataFrame({
        "FPR": fpr,
        "TPR": tpr,
        "Threshold": thresholds_padded,
        "Model": name,
        "ROC_AUC": auc_score,
    })
    roc_data[name] = roc_df

    pre_auc, rec_auc, thr_auc = precision_recall_curve(y_true_all, y_prob_all)
    pr_auc = average_precision_score(y_true_all, y_prob_all)
    plt_PRAUC.plot(rec_auc, pre_auc, label=f"{name} (PR-AUC = {pr_auc:.2f})")

    pr_df = pd.DataFrame({
        "Recall": rec_auc,
        "Precision": pre_auc,
        "Threshold": np.append(thr_auc, np.nan),
        "Model": name,
        "PR_AUC": pr_auc,
    })
    pr_data[name] = pr_df

    # ----------------------------
    # CHANGED: Use repeat-level averages (10 values) instead of fold-level (50 values)
    # Report thresholded metrics as mean±std across repeats
    # ----------------------------
    auc_fold_mean = np.nanmean(auc_per_repeat)
    auc_fold_std = np.nanstd(auc_per_repeat)

    prauc_fold_mean = np.nanmean(prauc_per_repeat)
    prauc_fold_std = np.nanstd(prauc_per_repeat)

    precision_mean = np.nanmean(precision_per_repeat)
    precision_std = np.nanstd(precision_per_repeat)

    recall_mean = np.nanmean(recall_per_repeat)
    recall_std = np.nanstd(recall_per_repeat)

    specificity_mean = np.nanmean(specificity_per_repeat)
    specificity_std = np.nanstd(specificity_per_repeat)

    f1_threshold_mean = np.nanmean(f1_per_repeat)
    f1_threshold_std = np.nanstd(f1_per_repeat)

    # CHANGED: metrics_rows now stores publishable fold-wise means/stds
    metrics_rows.append({
        "Model": name,

        # Keep pooled OOF AUCs (fine to export), but DON'T rely on them as primary claims
        "ROC_AUC_Pooled_OOF": auc_score,          # CHANGED name
        "PR_AUC_Pooled_OOF": pr_auc,              # CHANGED name

        # Repeat-level AUC summaries (10 repeats, each averaging 5 CV folds)
        "ROC_AUC_Repeat_Mean": auc_fold_mean,
        "ROC_AUC_Repeat_Std": auc_fold_std,
        "PR_AUC_Repeat_Mean": prauc_fold_mean,
        "PR_AUC_Repeat_Std": prauc_fold_std,

        # Repeat-level thresholded metric summaries (train-chosen threshold, test-evaluated)
        "Precision_Repeat_Mean": precision_mean,
        "Precision_Repeat_Std": precision_std,
        "Recall_Repeat_Mean": recall_mean,
        "Recall_Repeat_Std": recall_std,
        "Sensitivity_Repeat_Mean": recall_mean,
        "Sensitivity_Repeat_Std": recall_std,
        "Specificity_Repeat_Mean": specificity_mean,
        "Specificity_Repeat_Std": specificity_std,
        "F1_Threshold_Repeat_Mean": f1_threshold_mean,
        "F1_Threshold_Repeat_Std": f1_threshold_std,

        # Keep your existing CV-F1 mean from sklearn (still useful)
        "F1_CV_Mean": f1_mean,

        # Store per-repeat averages (10 values: one per repeat, averaging 5 folds within each)
        "F1_per_repeat": [float(val) if not pd.isna(val) else val for val in f1_per_repeat],
        "AUC_per_repeat": [float(val) if not pd.isna(val) else val for val in auc_per_repeat],
        "PRAUC_per_repeat": [float(val) if not pd.isna(val) else val for val in prauc_per_repeat],
        "Precision_per_repeat": [float(val) if not pd.isna(val) else val for val in precision_per_repeat],
        "Recall_per_repeat": [float(val) if not pd.isna(val) else val for val in recall_per_repeat],
        "Specificity_per_repeat": [float(val) if not pd.isna(val) else val for val in specificity_per_repeat],
        "Thresholds_per_repeat": [float(val) if not pd.isna(val) else val for val in thresholds_per_repeat],
    })

    # Save results (CHANGED: store publishable fold-wise summaries as primary)
    results[name] = {
        "F1-score (Mean)": f1_mean,  # unchanged (sklearn CV)
        # CHANGED: use fold-mean thresholded F1 for the bar plot + reporting
        "f1-score": f1_threshold_mean,
        "AUC": auc_fold_mean,                  # CHANGED: fold-mean AUROC
        "AUC_std": auc_fold_std,               # ADDED
        "PR_AUC": prauc_fold_mean,             # ADDED
        "PR_AUC_std": prauc_fold_std,          # ADDED
        "Precision": precision_mean,           # CHANGED: fold-mean precision
        "Precision_std": precision_std,        # ADDED
        "Recall": recall_mean,                 # CHANGED: fold-mean recall
        "Recall_std": recall_std,              # ADDED
        "Sensitivity": recall_mean,
        "Sensitivity_std": recall_std,         # ADDED
        "Specificity": specificity_mean,       # CHANGED
        "Specificity_std": specificity_std,    # ADDED
        "Model": pipeline,
        "AUC_per_repeat": [float(val) if not pd.isna(val) else val for val in auc_per_repeat],
        "PRAUC_per_repeat": [float(val) if not pd.isna(val) else val for val in prauc_per_repeat],
        "Thresholds_per_repeat": [float(val) if not pd.isna(val) else val for val in thresholds_per_repeat],
    }

    # Display predictions
    # CHANGED: print repeat-level summaries (10 values, each averaging 5 CV folds)
    print(f"\n{name}:")
    print(f"F1-Score (mean, sklearn CV scoring): {f1_mean:.3f}")
    print(f"AUROC (repeat mean ± std): {auc_fold_mean:.3f} ± {auc_fold_std:.3f} | pooled OOF AUROC (for curve): {auc_score:.3f}")
    print(f"AUPRC (repeat mean ± std): {prauc_fold_mean:.3f} ± {prauc_fold_std:.3f} | pooled OOF AUPRC (for curve): {pr_auc:.3f}")
    print(f"Precision (repeat mean ± std): {precision_mean:.3f} ± {precision_std:.3f}")
    print(f"Recall/Sensitivity (repeat mean ± std): {recall_mean:.3f} ± {recall_std:.3f}")
    print(f"Specificity (repeat mean ± std): {specificity_mean:.3f} ± {specificity_std:.3f}")
    print(f"F1 @ train-chosen threshold (repeat mean ± std): {f1_threshold_mean:.3f} ± {f1_threshold_std:.3f}")
    print(f"AUROC per repeat (10 values): {[float(x) if not pd.isna(x) else x for x in np.round(auc_per_repeat, 3).tolist()]}")
    print(f"AUPRC per repeat (10 values): {[float(x) if not pd.isna(x) else x for x in np.round(prauc_per_repeat, 3).tolist()]}")

# Proper indentation for Excel export (unchanged)
metrics_df = pd.DataFrame(metrics_rows)

with pd.ExcelWriter("classifier_metrics.xlsx", engine="openpyxl") as writer:
    metrics_df.to_excel(writer, sheet_name="Metrics", index=False)
    for name, roc_df in roc_data.items():
        roc_df.to_excel(writer, sheet_name=f"{name} - ROC", index=False)
    for name, pr_df in pr_data.items():
        pr_df.to_excel(writer, sheet_name=f"{name} - PR", index=False)

print("\n✓ Metrics exported to classifier_metrics.xlsx")
print("\n💡 For holdout validation with multiple runs, use: python3 validation_analysis.py")

# Stop execution here 
'''
import sys
print("\n" + "="*80)
print("✅ CLASSIFIER METRICS GENERATED - Stopping execution as requested")
print("="*80)
sys.exit(0)
'''
# === Finalize ROC subplot ===
plt_ROC.plot([0, 1], [0, 1], "k--", label="Random Guess")
plt_ROC.set_xlabel("False Positive Rate", fontsize=12, color="black")
plt_ROC.set_ylabel("True Positive Rate", fontsize=12, color="black")
plt_ROC.legend(loc="lower right", fontsize=10)
plt_ROC.grid(True)
plt_ROC.tick_params(axis="both", colors="black", labelsize=10)

# === Finalize PR-AUC subplot ===
plt_PRAUC.set_xlabel("Recall", fontsize=12, color="black")
plt_PRAUC.set_ylabel("Precision", fontsize=12, color="black")
plt_PRAUC.legend(loc="lower left", fontsize=10)
plt_PRAUC.grid(True)
plt_PRAUC.tick_params(axis="both", colors="black", labelsize=10)

# === Final layout + show ONCE ===
fig.tight_layout()
plt.show()


# === F1 Bar Plot ===
# CHANGED implicitly: results[name]["f1-score"] is now fold-mean thresholded F1 (publishable)
f1_scores = [results[name]["f1-score"] for name in results]
plt.figure(figsize=(10, 6))
plt.bar(results.keys(), f1_scores)
plt.xlabel("Classifier", fontsize=12, color='black')
plt.ylabel("F1 (Fold-Mean @ Train-Chosen Threshold)", fontsize=12, color='black')  # CHANGED label
plt.title("Classifier Performance Comparison", fontsize=14, color='black')
plt.ylim(0, 1)
plt.xticks(rotation=45, fontsize=10, color='black')
plt.yticks(fontsize=10, color='black')
plt.tight_layout()
plt.show()

# === FEATURE IMPORTANCE ===
# Only tree-based models have feature_importances_ attribute
tree_models = ["Random Forest", "XGBoost", "CatBoost"]

for name in tree_models:
    model = results[name]["Model"]
    if hasattr(model, "named_steps"):  # It's a pipeline
        clf = model.named_steps["clf"]
    else:
        clf = model

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        sorted_idx = np.argsort(importances)[::-1][:50]  # Top 50
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(sorted_idx)), importances[sorted_idx][::-1])
        plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx][::-1], fontsize=10, color='black')
        plt.xlabel("Feature Importance", fontsize=12, color='black')
        plt.title(f"{name} - Top Features", fontsize=14, color='black')
        plt.xticks(fontsize=10, color='black')
        plt.tight_layout()
        plt.show()

# %%
"""Feature Selection / Importance"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import RFECV, RFE, mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier


tree_models = ["Random Forest", "XGBoost", "CatBoost"]
# === 1. Permutation Importance ===

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name in tree_models:
    model = results[name]["Model"]  # full pipeline or raw model

    # Store importances across folds
    importances_list = []

    for train_idx, test_idx in cv.split(X, Y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = Y.iloc[train_idx], Y.iloc[test_idx]

        # Fit the model on the training fold
        model.fit(X_train, y_train)

        # Compute permutation importance on the test fold
        perm = permutation_importance(model, X_test, y_test, n_repeats=20, random_state=42)
        importances_list.append(perm.importances_mean)

    # Average importances across folds
    importances_avg = np.mean(importances_list, axis=0)

    # Select top 15 features
    sorted_idx = np.argsort(importances_avg)[::-1][:50]

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(sorted_idx)), importances_avg[sorted_idx][::-1])
    plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx][::-1], fontsize=10, color='black') # Adjusted
    plt.xlabel("Permutation Importance (mean across CV folds)", fontsize=12, color='black') # Adjusted
    plt.title(f"{name} - Top Features (Permutation Importance, CV-averaged)", fontsize=14, color='black') # Adjusted
    plt.xticks(fontsize=10, color='black') # Adjusted
    plt.tight_layout()
    plt.show()

# === 2. RFE ===
estimator = RandomForestClassifier(n_estimators=100, random_state=42)
rfe = RFE(estimator, n_features_to_select=1, step=1)
rfe.fit(X, Y)

# Get feature rankings (1 = most important)
ranking = rfe.ranking_
support = rfe.support_

# Plot ranking (lower = better)
plt.figure(figsize=(8,5))
plt.plot(range(1, len(ranking)+1), np.sort(ranking), marker='o')
plt.xlabel("Features (sorted by rank)", fontsize=12, color='black') # Adjusted
plt.ylabel("RFE Rank (1 = most important)", fontsize=12, color='black') # Adjusted
plt.title("RFE - Feature Ranking", fontsize=14, color='black') # Adjusted
plt.grid(True)
plt.xticks(fontsize=10, color='black') # Adjusted
plt.yticks(fontsize=10, color='black') # Adjusted
plt.show()

# Top-ranked features
# You can set your own cutoff, e.g. rank <= 10 or select the first N manually
top_features_idx = np.argsort(ranking)[:10]
top_features = [feature_names[i] for i in top_features_idx]

print("Top Features (RFE):", top_features)

# === 3. Mutual Information ===
mi = mutual_info_classif(X, Y, discrete_features=False, random_state=42)
sorted_idx = np.argsort(mi)[::-1][:50]

plt.figure(figsize=(10,6))
plt.barh(range(len(sorted_idx)), mi[sorted_idx][::-1])
plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx][::-1], fontsize=10, color='black') # Adjusted
plt.xlabel("Mutual Information", fontsize=12, color='black') # Adjusted
plt.title("Top Features (Mutual Information)", fontsize=14, color='black') # Adjusted
plt.xticks(fontsize=10, color='black') # Adjusted
plt.tight_layout()
plt.show()

import pandas as pd

# === Collect dataframes for Excel ===
excel_data = {}

# 1. Tree-based feature importance (from your loop above)
for name in tree_models:
    model = results[name]["Model"]
    if hasattr(model, "named_steps"):
        # Check if the pipeline step is named 'clf' or 'svm'
        if 'clf' in model.named_steps:
            clf = model.named_steps["clf"]
        elif 'svm' in model.named_steps:
            clf = model.named_steps["svm"]
        else:
            # Handle other potential pipeline structures if necessary
            print(f"Warning: Could not find 'clf' or 'svm' step in pipeline for {name}")
            continue # Skip this model if step not found
    else:
        clf = model

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)
        excel_data[f"{name} - Feature Importance"] = df


# 2. Permutation importance (we already computed importances_avg in your loop)
for name in tree_models:
    model = results[name]["Model"]
    importances_list = []
    for train_idx, test_idx in cv.split(X, Y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = Y.iloc[train_idx], Y.iloc[test_idx]
        model.fit(X_train, y_train)
        perm = permutation_importance(model, X_test, y_test, n_repeats=20, random_state=42, n_jobs=-1)
        importances_list.append(perm.importances_mean)

    importances_avg = np.mean(importances_list, axis=0)
    df = pd.DataFrame({
        "Feature": feature_names,
        "Permutation Importance (avg)": importances_avg
    }).sort_values(by="Permutation Importance (avg)", ascending=False)
    excel_data[f"{name} - Permutation Importance"] = df

df_rfe = pd.DataFrame({
    "Feature": feature_names,
    "Selected": support,
    "Ranking": ranking
}).sort_values(by="Ranking")

excel_data["RFE"] = df_rfe

# 4. Mutual Information
df_mi = pd.DataFrame({
    "Feature": feature_names,
    "Mutual Information": mi
}).sort_values(by="Mutual Information", ascending=False)
excel_data["Mutual Information"] = df_mi

# === Save all to Excel ===
with pd.ExcelWriter("feature_selection_results.xlsx", engine="openpyxl") as writer:
    for sheet_name, df in excel_data.items():
        df.to_excel(writer, sheet_name=sheet_name[:31], index=False)

print("Excel file 'feature_selection_results.xlsx' created.")

# %%
"""Ranking Table"""

combined_df = None

for name, df in excel_data.items():
    df_renamed = df.copy()

    # Rename all non-Feature columns to include model name
    df_renamed = df_renamed.rename(
        columns={col: f"{name}_{col}" for col in df.columns if col != "Feature"}
    )

    if combined_df is None:
        combined_df = df_renamed
    else:
        combined_df = combined_df.merge(
            df_renamed,
            on="Feature",
            how="outer"
        )

# combined_df.drop("RFE_Selected", inplace=True)

ranking_df = combined_df.copy()

# Rank each importance column (exclude Feature)
importance_cols = [c for c in ranking_df.columns if c != "Feature"]

ranking_df[importance_cols] = (
    ranking_df[importance_cols]
    .rank(ascending=False, method="average")
)

# Sum of ranks across models/metrics
ranking_df["Rank_Sum"] = ranking_df[importance_cols].sum(axis=1)

# Sort by best (lowest) total rank
ranking_df = ranking_df.sort_values("Rank_Sum").reset_index(drop=True)
print(ranking_df)

from sklearn.feature_selection import RFE

k = 8
rfe9 = RFE(estimator, n_features_to_select=k, step=1)
rfe9.fit(X, Y)

idx9 = np.where(rfe9.support_)[0]
features_at_9 = [feature_names[i] for i in idx9]
print("Features at k=8 (RFE):", features_at_9)

# %%
"""SVM/Catboost Model Training + SHAP"""

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import shap
import matplotlib.pyplot as plt

# ===== Ensemble Model Wrapper Catboost & RF =====
class EnsembleModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.rf = RandomForestClassifier(n_estimators=200, random_state=42)
        self.catboost = CatBoostClassifier(verbose=0, random_state=42)

    def fit(self, X, Y):
        # Standardize for RF (optional — RF isn't as sensitive but we can keep for consistency)
        X_scaled = self.scaler.fit_transform(X)
        self.rf.fit(X_scaled, Y)
        self.catboost.fit(X, Y)
        return self

    def predict_proba(self, X):
        rf_probs = self.rf.predict_proba(self.scaler.transform(X))[:, 1]
        cat_probs = self.catboost.predict_proba(X)[:, 1]
        return (rf_probs + cat_probs) / 2  # Average the probabilities

    def predict(self, X):
        probs = self.predict_proba(X)
        return (probs > 0.5).astype(int)


# ===== Data =====
df = df_imputed_rounded
X = df.iloc[:-10, :-1]
Y = df.iloc[:-10, -1]

# ===== SHAP collection =====
all_shap_values = []
all_X = []

# ===== Cross-validation setup =====
cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)

for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, Y)):
    print(f"\nFold {fold_idx + 1}")

    # Split data
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    Y_train, Y_test = Y.iloc[train_idx], Y.iloc[test_idx]

    # Train ensemble model
    ensemble_model = EnsembleModel()
    ensemble_model.fit(X_train, Y_train)

    # Predictions
    ensemble_preds = ensemble_model.predict(X_test)
    acc = accuracy_score(Y_test, ensemble_preds)
    print(f"Ensemble Accuracy: {acc:.3f}")

    # SHAP for CatBoost (faster)
    cat_explainer = shap.TreeExplainer(ensemble_model.catboost)
    cat_shap_values = cat_explainer.shap_values(X_train, check_additivity=False)

    all_shap_values.append(cat_shap_values)
    all_X.append(X_train)

# ===== Concatenate all folds =====
shap_vals_concat = np.vstack(all_shap_values)
X_concat = pd.concat(all_X, axis=0)

# ===== Create SHAP Explanation object =====
shap_exp = shap.Explanation(
    values=shap_vals_concat,
    data=X_concat.values,
    feature_names=X.columns.tolist()  #  Uses your dataset's column names automatically
)

# ===== Plot =====
shap.plots.beeswarm(shap_exp)

# %%
"""50/10 split train model"""

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier
import shap

# ===== CatBoost Only Model =====
class CatBoostModel:
    def __init__(self):
        self.model = CatBoostClassifier(verbose=0, random_state=42)

    def fit(self, X, Y):
        self.model.fit(X, Y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X):
        probs = self.predict_proba(X)
        return (probs > 0.5).astype(int)


# ===== Data =====
df = df_imputed_rounded.copy()
X_full = df.iloc[:, :-1]
Y_full = df.iloc[:, -1]

# ===== Outer loop: Repeat 5 random hidden-patient runs =====
results = []

for run in range(5):
    print(f"\n=== Run {run+1} ===")

    # Randomly select 10 patients to hide completely
    hidden_idx = np.random.choice(X_full.index, size=10, replace=False)
    X_hidden = X_full.loc[hidden_idx]
    Y_hidden = Y_full.loc[hidden_idx]

    # Remaining patients for CV
    X = X_full.drop(hidden_idx)
    Y = Y_full.drop(hidden_idx)

    # ===== Cross-validation training (like your code) =====
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)
    all_shap_values, all_X = [], []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, Y)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        Y_train, Y_test = Y.iloc[train_idx], Y.iloc[test_idx]

        # Train CatBoost
        cat_model = CatBoostModel()
        cat_model.fit(X_train, Y_train)

        # (Optional: Evaluate CV performance)
        preds = cat_model.predict(X_test)
        acc = accuracy_score(Y_test, preds)
        print(f"Fold {fold_idx+1} CV Accuracy: {acc:.3f}")

        # Collect SHAP values if needed
        cat_explainer = shap.TreeExplainer(cat_model.model)
        cat_shap_values = cat_explainer.shap_values(X_train, check_additivity=False)
        all_shap_values.append(cat_shap_values)
        all_X.append(X_train)

    # ===== After CV, retrain on ALL available patients (except hidden ones) =====
    final_model = CatBoostModel()
    final_model.fit(X, Y)

    # Test on the hidden 10 patients
    hidden_preds = final_model.predict(X_hidden)

    run_result = {
        "run": run+1,
        "hidden_indices": hidden_idx.tolist(),
        "true_labels": Y_hidden.values.tolist(),
        "predictions": hidden_preds.tolist()
    }
    results.append(run_result)

    print("Hidden patient indices:", run_result["hidden_indices"])
    print("True labels:           ", run_result["true_labels"])
    print("Predictions:           ", run_result["predictions"])


# ===== Collect all results in DataFrame =====
all_results = []
for r in results:
    for i, idx in enumerate(r["hidden_indices"]):
        all_results.append({
            "run": r["run"],
            "patient_index": idx,
            "true_label": r["true_labels"][i],
            "prediction": r["predictions"][i]
        })

results_df = pd.DataFrame(all_results)
results_df.to_excel('Testing_New_Patients_Results.xlsx')
print("Results saved to Testing_New_Patients_Results.xlsx")

# %%
print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)
print("\n📊 Generated files:")
print("  ✅ imputed_data_highlighted_miceforest.xlsx - Imputed dataset with highlighted cells")
print("  ✅ feature_accuracy_vs_features.xlsx - Incremental feature addition results")
print("  ✅ classifier_metrics.xlsx - Performance metrics for all 5 models")
print("  ✅ feature_selection_results.xlsx - Feature importance rankings")
print("  ✅ Testing_New_Patients_Results.xlsx - Hidden patient prediction results")
print("\n🎯 5-Model Suite Performance:")
print("  • Logistic Regression (L2)")
print("  • Elastic Net")
print("  • Random Forest")
print("  • XGBoost")
print("  • CatBoost")
print("\n💡 Next steps:")
print("  • Run validation_analysis.py for holdout validation (100 random splits)")
print("  • Check multiple_runs_validation.xlsx for overfitting assessment")
print("  • Proceed to Phase 2 TODOs: Hyperparameter tuning and Two-Model Framework")
print("="*80)

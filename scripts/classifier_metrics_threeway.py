#!/usr/bin/env python3
"""
Three-Way Coagulation vs Clinical Analysis
Compares: Coagulation Only | Clinical Only | Full Dataset

Components:
1. Three-way model comparison (5 models x 3 feature sets)
2. 4-method stability selection for feature importance within each group
3. Interaction analysis (synergistic vs additive)
4. DeLong test for statistical AUC comparison
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, roc_curve, average_precision_score, 
    precision_recall_curve, f1_score, confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import mutual_info_classif, SelectKBest, f_classif
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.utils import resample
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from scipy import stats
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input data file
FILENAME = DATA_DIR / "7.24.25 BME and Clinical - Correct_BME_Clinical.csv"
OUTPUT_PREFIX = "threeway_analysis_full_n63"
DATASET_DESCRIPTION = "Full Dataset (n=63)"

# Feature categorization
COAGULATION_FEATURES = [
    'Maximum Stiffness (Pa)',
    'Time to Half Maximum Stiffness (s)',
    'Clotting Rate (Pa/s)',
    'tPA Conc (ng/mL)',
    'Ddimer Conc (ug/mL)',
    'Maximum Optical Density (OD)',
    'Time to Half Maximum OD (s)',
    'Clotting Rate (OD/s)',
    'Lysis at One Hour (%)',
    'Fibrin Density (%)',
    'Fiber Length (um)',
    'Pore Diameter (um)',
    'Fibrinogen (mg/mL)',
    'Lag Time (min)',
    'Peak Thrombin (nM)',
    'Time to peak (min)',
    'Velocity Index (RU)',
    'ETP (nM)',
    'ptt',
    'pt',
    'inr'
]

CLINICAL_FEATURES = [
    'Injury Mechanism',
    'Injury Pattern',
    'Injury Severity Score (ISS)',
    'etoh',
    'hgb',
    'bicarb',
    'sbp',
    'dbp',
    'hr',
    'sat',
    'rr',
    'gcs',
    'thora',
    'arrest',
    'blood24',
    'airway',
    'hemorrhage',
    'tbi_sci___1',
    'tbi_sci___2',
    'dvt',
    'pe',
    'stroke',
    'mi_new'
]

# Stability selection configuration
N_BOOTSTRAP = 1000
SUBSAMPLE_SIZE = 0.5
SELECTION_THRESHOLD = 0.75  # 75% threshold

print("="*80)
print("THREE-WAY COAGULATION VS CLINICAL ANALYSIS")
print("="*80)
print(f"Dataset: {DATASET_DESCRIPTION}")
print(f"Coagulation features: {len(COAGULATION_FEATURES)}")
print(f"Clinical features: {len(CLINICAL_FEATURES)}")

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================
print("\n" + "="*80)
print("PART 0: DATA LOADING")
print("="*80)

raw_df = pd.read_csv(FILENAME, header=0)
patient_ids = raw_df.iloc[:, 0].copy()
df = raw_df.iloc[:, 1:]
df = df.map(lambda x: pd.to_numeric(str(x).replace('*', ''), errors='coerce'))

print(f"Loaded: {len(df)} patients, {df.shape[1]-1} features")

# Impute missing data
imputer = IterativeImputer(max_iter=5, random_state=42)
df_imputed = pd.DataFrame(
    imputer.fit_transform(df),
    columns=df.columns,
    index=df.index
)

# Create feature subsets
X_full = df_imputed.iloc[:, :-1]
Y = df_imputed.iloc[:, -1]

# Validate feature lists exist in dataset
coag_available = [f for f in COAGULATION_FEATURES if f in X_full.columns]
clin_available = [f for f in CLINICAL_FEATURES if f in X_full.columns]

print(f"Coagulation features available: {len(coag_available)}/{len(COAGULATION_FEATURES)}")
print(f"Clinical features available: {len(clin_available)}/{len(CLINICAL_FEATURES)}")

X_coag = X_full[coag_available]
X_clin = X_full[clin_available]

print(f"\nClass distribution: {int((Y == 0).sum())} Survivors, {int((Y == 1).sum())} Deceased")

# ============================================================================
# CLASSIFIER DEFINITIONS
# ============================================================================
def get_classifiers():
    """Return fresh classifier instances"""
    return {
        "Logistic Regression (L2)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(penalty='l2', C=1.0, max_iter=1000, random_state=42, solver='lbfgs'))
        ]),
        "Elastic Net": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(penalty='elasticnet', l1_ratio=0.5, C=1.0, solver='saga', max_iter=2000, random_state=42))
        ]),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=3, min_samples_split=6, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, min_child_weight=3, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, random_state=42, eval_metric='logloss', use_label_encoder=False),
        "CatBoost": CatBoostClassifier(iterations=200, depth=4, learning_rate=0.05, l2_leaf_reg=3, random_state=42, verbose=0, thread_count=-1)
    }

# ============================================================================
# PART 1: THREE-WAY MODEL COMPARISON
# ============================================================================
print("\n" + "="*80)
print("PART 1: THREE-WAY MODEL COMPARISON")
print("="*80)

def run_classifier_analysis(X, Y, feature_set_name):
    """Run all 5 classifiers on a feature set"""
    print(f"\n  Analyzing: {feature_set_name} ({X.shape[1]} features)")
    
    classifiers = get_classifiers()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    
    results = {}
    metrics_rows = []
    roc_data = {}
    
    for name, clf in classifiers.items():
        auc_per_fold = []
        prauc_per_fold = []
        y_true_all = []
        y_prob_all = []
        
        for train_idx, test_idx in cv.split(X, Y):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = Y.iloc[train_idx], Y.iloc[test_idx]
            
            clf.fit(X_train, y_train)
            
            try:
                probs = clf.predict_proba(X_test)[:, 1]
            except:
                probs = clf.decision_function(X_test)
            
            try:
                auc_per_fold.append(roc_auc_score(y_test, probs))
            except:
                auc_per_fold.append(np.nan)
            
            try:
                prauc_per_fold.append(average_precision_score(y_test, probs))
            except:
                prauc_per_fold.append(np.nan)
            
            y_true_all.extend(y_test)
            y_prob_all.extend(probs)
        
        y_true_all = np.array(y_true_all)
        y_prob_all = np.array(y_prob_all)
        
        # Compute repeat-level averages
        n_splits, n_repeats = 5, 10
        auc_per_repeat = [np.nanmean(auc_per_fold[i*n_splits:(i+1)*n_splits]) for i in range(n_repeats)]
        prauc_per_repeat = [np.nanmean(prauc_per_fold[i*n_splits:(i+1)*n_splits]) for i in range(n_repeats)]
        
        auc_mean = np.nanmean(auc_per_repeat)
        auc_std = np.nanstd(auc_per_repeat)
        prauc_mean = np.nanmean(prauc_per_repeat)
        
        # Pooled ROC
        fpr, tpr, _ = roc_curve(y_true_all, y_prob_all)
        pooled_auc = roc_auc_score(y_true_all, y_prob_all)
        
        roc_data[name] = pd.DataFrame({"FPR": fpr, "TPR": tpr, "Model": name})
        
        results[name] = {
            "AUC": auc_mean,
            "AUC_std": auc_std,
            "PRAUC": prauc_mean,
            "Pooled_AUC": pooled_auc,
            "y_true": y_true_all,
            "y_prob": y_prob_all
        }
        
        metrics_rows.append({
            "Model": name,
            "Feature_Set": feature_set_name,
            "N_Features": X.shape[1],
            "ROC_AUC_Mean": float(auc_mean),
            "ROC_AUC_Std": float(auc_std),
            "PR_AUC_Mean": float(prauc_mean),
            "Pooled_AUC": float(pooled_auc),
            "AUC_per_repeat": ", ".join([f"{x:.3f}" for x in auc_per_repeat])
        })
        
        print(f"    {name}: AUC = {auc_mean:.3f} ± {auc_std:.3f}")
    
    return results, metrics_rows, roc_data

# Run three-way analysis
print("\n--- Running Coagulation Only ---")
results_coag, metrics_coag, roc_coag = run_classifier_analysis(X_coag, Y, f"Coagulation Only ({len(coag_available)})")

print("\n--- Running Clinical Only ---")
results_clin, metrics_clin, roc_clin = run_classifier_analysis(X_clin, Y, f"Clinical Only ({len(clin_available)})")

print("\n--- Running Full Dataset ---")
results_full, metrics_full, roc_full = run_classifier_analysis(X_full, Y, f"Full Dataset ({X_full.shape[1]})")

# ============================================================================
# PART 2: 4-METHOD STABILITY SELECTION FOR EACH GROUP
# ============================================================================
print("\n" + "="*80)
print("PART 2: 4-METHOD STABILITY SELECTION")
print("="*80)

def run_stability_selection(X, Y, group_name):
    """Run 4-method stability selection on a feature group"""
    print(f"\n  Running stability selection for: {group_name}")
    print(f"  Configuration: {N_BOOTSTRAP} bootstraps, {SUBSAMPLE_SIZE*100:.0f}% subsample, {SELECTION_THRESHOLD*100:.0f}% threshold")
    
    feature_names = X.columns.tolist()
    n_features = len(feature_names)
    
    # Initialize selection arrays
    rf_selections = np.zeros((N_BOOTSTRAP, n_features))
    mi_selections = np.zeros((N_BOOTSTRAP, n_features))
    et_selections = np.zeros((N_BOOTSTRAP, n_features))
    skb_selections = np.zeros((N_BOOTSTRAP, n_features))
    
    k_select = max(1, n_features // 2)  # Top 50% for SelectKBest
    
    for i in range(N_BOOTSTRAP):
        if (i + 1) % 200 == 0:
            print(f"    Progress: {i+1}/{N_BOOTSTRAP}")
        
        # Bootstrap subsample
        indices = resample(range(len(X)), n_samples=int(SUBSAMPLE_SIZE * len(X)), 
                          random_state=42+i, stratify=Y)
        X_boot = X.iloc[indices]
        y_boot = Y.iloc[indices]
        
        # Method 1: Random Forest
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=2, random_state=42+i, n_jobs=-1)
        rf.fit(X_boot, y_boot)
        imp_rf = rf.feature_importances_
        rf_selections[i, :] = (imp_rf >= np.median(imp_rf)).astype(int)
        
        # Method 2: Mutual Information
        mi_scores = mutual_info_classif(X_boot, y_boot, random_state=42+i)
        mi_selections[i, :] = (mi_scores >= np.median(mi_scores)).astype(int)
        
        # Method 3: Extra Trees
        et = ExtraTreesClassifier(n_estimators=100, max_depth=5, min_samples_leaf=2, random_state=42+i, n_jobs=-1)
        et.fit(X_boot, y_boot)
        imp_et = et.feature_importances_
        et_selections[i, :] = (imp_et >= np.median(imp_et)).astype(int)
        
        # Method 4: SelectKBest
        selector = SelectKBest(f_classif, k=k_select)
        selector.fit(X_boot, y_boot)
        skb_selections[i, :] = selector.get_support().astype(int)
    
    # Calculate selection probabilities
    rf_probs = rf_selections.mean(axis=0)
    mi_probs = mi_selections.mean(axis=0)
    et_probs = et_selections.mean(axis=0)
    skb_probs = skb_selections.mean(axis=0)
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'Feature': feature_names,
        'RandomForest': rf_probs,
        'MutualInfo': mi_probs,
        'ExtraTrees': et_probs,
        'SelectKBest': skb_probs
    })
    
    results_df['Average_Probability'] = results_df[['RandomForest', 'MutualInfo', 'ExtraTrees', 'SelectKBest']].mean(axis=1)
    results_df['N_Methods_75pct'] = (results_df[['RandomForest', 'MutualInfo', 'ExtraTrees', 'SelectKBest']] >= SELECTION_THRESHOLD).sum(axis=1)
    results_df['Consensus'] = results_df['Average_Probability'] >= SELECTION_THRESHOLD
    
    results_df = results_df.sort_values('Average_Probability', ascending=False).reset_index(drop=True)
    
    consensus_features = results_df[results_df['Consensus']]['Feature'].tolist()
    print(f"  Consensus features (avg >= {SELECTION_THRESHOLD*100:.0f}%): {len(consensus_features)}")
    
    return results_df, consensus_features

# Run stability selection for both groups
print("\n--- Coagulation Features ---")
coag_selection_df, coag_consensus = run_stability_selection(X_coag, Y, "Coagulation")

print("\n--- Clinical Features ---")
clin_selection_df, clin_consensus = run_stability_selection(X_clin, Y, "Clinical")

# ============================================================================
# PART 3: INTERACTION ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("PART 3: INTERACTION ANALYSIS")
print("="*80)

# Use best model for interaction analysis (typically Random Forest or CatBoost)
best_model = "Random Forest"

auc_coag = results_coag[best_model]['AUC']
auc_clin = results_clin[best_model]['AUC']
auc_full = results_full[best_model]['AUC']

print(f"\nUsing {best_model} for interaction analysis:")
print(f"  Coagulation AUC: {auc_coag:.3f}")
print(f"  Clinical AUC:    {auc_clin:.3f}")
print(f"  Full AUC:        {auc_full:.3f}")

# Method 1: Additive Expectation Test
expected_additive = (auc_coag + auc_clin) / 2
observed = auc_full
synergy_score = observed - expected_additive

print(f"\n--- Method 1: Additive Expectation Test ---")
print(f"  Expected (additive): {expected_additive:.3f}")
print(f"  Observed (full):     {observed:.3f}")
print(f"  Synergy score:       {synergy_score:+.3f}")

if synergy_score > 0.02:
    synergy_interpretation = "SYNERGISTIC - Full model exceeds additive expectation"
elif synergy_score < -0.02:
    synergy_interpretation = "REDUNDANT - Information overlap reduces combined performance"
else:
    synergy_interpretation = "ADDITIVE - Features contribute independently"
print(f"  Interpretation: {synergy_interpretation}")

# Method 2: Information Gain Analysis
gain_adding_coag = auc_full - auc_clin  # Gain from adding coag to clinical
gain_adding_clin = auc_full - auc_coag  # Gain from adding clinical to coag

print(f"\n--- Method 2: Information Gain Analysis ---")
print(f"  Gain from adding coagulation to clinical: {gain_adding_coag:+.3f}")
print(f"  Gain from adding clinical to coagulation: {gain_adding_clin:+.3f}")

if gain_adding_coag > gain_adding_clin:
    gain_interpretation = "Coagulation provides MORE incremental value than clinical"
elif gain_adding_clin > gain_adding_coag:
    gain_interpretation = "Clinical provides MORE incremental value than coagulation"
else:
    gain_interpretation = "Both provide EQUAL incremental value"
print(f"  Interpretation: {gain_interpretation}")

# Method 3: Correlation Analysis
print(f"\n--- Method 3: Feature Correlation Analysis ---")

# Get top features from each group
top_coag = coag_selection_df.head(5)['Feature'].tolist()
top_clin = clin_selection_df.head(5)['Feature'].tolist()

# Compute cross-correlations
cross_corr_matrix = []
for coag_feat in top_coag:
    row = []
    for clin_feat in top_clin:
        if coag_feat in X_full.columns and clin_feat in X_full.columns:
            corr = X_full[coag_feat].corr(X_full[clin_feat])
            row.append(corr)
        else:
            row.append(np.nan)
    cross_corr_matrix.append(row)

cross_corr_df = pd.DataFrame(cross_corr_matrix, index=top_coag, columns=top_clin)
mean_cross_corr = np.nanmean(np.abs(cross_corr_df.values))

print(f"  Mean |correlation| between top coag and clinical features: {mean_cross_corr:.3f}")
if mean_cross_corr < 0.3:
    corr_interpretation = "LOW correlation - features provide complementary information"
elif mean_cross_corr < 0.6:
    corr_interpretation = "MODERATE correlation - some information overlap"
else:
    corr_interpretation = "HIGH correlation - significant redundancy"
print(f"  Interpretation: {corr_interpretation}")

# ============================================================================
# PART 4: DELONG TEST FOR AUC COMPARISON
# ============================================================================
print("\n" + "="*80)
print("PART 4: STATISTICAL COMPARISON (DeLong Test)")
print("="*80)

def delong_test(y_true1, y_prob1, y_true2, y_prob2):
    """
    Simplified DeLong test approximation using bootstrap
    Returns z-statistic and p-value for AUC difference
    """
    n_bootstrap = 1000
    auc_diffs = []
    
    for _ in range(n_bootstrap):
        idx = np.random.choice(len(y_true1), size=len(y_true1), replace=True)
        try:
            auc1 = roc_auc_score(y_true1[idx], y_prob1[idx])
            auc2 = roc_auc_score(y_true2[idx], y_prob2[idx])
            auc_diffs.append(auc1 - auc2)
        except:
            continue
    
    if len(auc_diffs) < 100:
        return np.nan, np.nan
    
    mean_diff = np.mean(auc_diffs)
    std_diff = np.std(auc_diffs)
    
    if std_diff == 0:
        return np.nan, np.nan
    
    z_stat = mean_diff / std_diff
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    
    return z_stat, p_value

# Pairwise comparisons using best model
print(f"\nPairwise AUC comparisons ({best_model}):")

# Coag vs Clinical
z1, p1 = delong_test(
    results_coag[best_model]['y_true'], results_coag[best_model]['y_prob'],
    results_clin[best_model]['y_true'], results_clin[best_model]['y_prob']
)
print(f"  Coagulation vs Clinical: z={z1:.3f}, p={p1:.4f}")

# Coag vs Full
z2, p2 = delong_test(
    results_coag[best_model]['y_true'], results_coag[best_model]['y_prob'],
    results_full[best_model]['y_true'], results_full[best_model]['y_prob']
)
print(f"  Coagulation vs Full:     z={z2:.3f}, p={p2:.4f}")

# Clinical vs Full
z3, p3 = delong_test(
    results_clin[best_model]['y_true'], results_clin[best_model]['y_prob'],
    results_full[best_model]['y_true'], results_full[best_model]['y_prob']
)
print(f"  Clinical vs Full:        z={z3:.3f}, p={p3:.4f}")

# ============================================================================
# PART 5: VISUALIZATIONS
# ============================================================================
print("\n" + "="*80)
print("PART 5: GENERATING VISUALIZATIONS")
print("="*80)

# Figure 1: ROC Comparison (3 panels)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

for ax, (title, results, roc_data) in zip(axes, [
    (f"Coagulation Only ({len(coag_available)} features)", results_coag, roc_coag),
    (f"Clinical Only ({len(clin_available)} features)", results_clin, roc_clin),
    (f"Full Dataset ({X_full.shape[1]} features)", results_full, roc_full)
]):
    for (name, roc_df), color in zip(roc_data.items(), colors):
        ax.plot(roc_df['FPR'], roc_df['TPR'], 
                label=f"{name} ({results[name]['AUC']:.2f})", 
                color=color, linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{OUTPUT_PREFIX}_ROC_comparison.png', dpi=300, bbox_inches='tight')
print(f"  Saved: {OUTPUT_PREFIX}_ROC_comparison.png")
plt.close()

# Figure 2: Coagulation Feature Selection Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
heatmap_data = coag_selection_df.set_index('Feature')[['RandomForest', 'MutualInfo', 'ExtraTrees', 'SelectKBest']]
sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='YlGnBu', 
           cbar_kws={'label': 'Selection Probability'}, ax=ax,
           linewidths=0.5, vmin=0, vmax=1)
ax.set_title('Coagulation Feature Selection (4 Methods)', fontsize=14, fontweight='bold')
ax.set_xlabel('Method', fontsize=12)
ax.set_ylabel('Feature', fontsize=12)
plt.tight_layout()
plt.savefig(f'{OUTPUT_PREFIX}_coag_heatmap.png', dpi=300, bbox_inches='tight')
print(f"  Saved: {OUTPUT_PREFIX}_coag_heatmap.png")
plt.close()

# Figure 3: Clinical Feature Selection Heatmap
fig, ax = plt.subplots(figsize=(10, 10))
heatmap_data = clin_selection_df.set_index('Feature')[['RandomForest', 'MutualInfo', 'ExtraTrees', 'SelectKBest']]
sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='YlGnBu', 
           cbar_kws={'label': 'Selection Probability'}, ax=ax,
           linewidths=0.5, vmin=0, vmax=1)
ax.set_title('Clinical Feature Selection (4 Methods)', fontsize=14, fontweight='bold')
ax.set_xlabel('Method', fontsize=12)
ax.set_ylabel('Feature', fontsize=12)
plt.tight_layout()
plt.savefig(f'{OUTPUT_PREFIX}_clinical_heatmap.png', dpi=300, bbox_inches='tight')
print(f"  Saved: {OUTPUT_PREFIX}_clinical_heatmap.png")
plt.close()

# Figure 4: Interaction Analysis Summary
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel A: AUC Comparison Bar Chart
ax1 = axes[0]
feature_sets = ['Coagulation\nOnly', 'Clinical\nOnly', 'Full\nDataset']
aucs = [auc_coag, auc_clin, auc_full]
colors_bar = ['#2E86AB', '#A23B72', '#F18F01']
bars = ax1.bar(feature_sets, aucs, color=colors_bar, edgecolor='black', linewidth=1.5)
ax1.axhline(y=expected_additive, color='red', linestyle='--', linewidth=2, label=f'Expected Additive ({expected_additive:.3f})')
ax1.set_ylabel('ROC-AUC', fontsize=12)
ax1.set_title(f'Three-Way AUC Comparison ({best_model})', fontsize=14, fontweight='bold')
ax1.set_ylim(0, 1)
ax1.legend(loc='lower right')
for bar, auc in zip(bars, aucs):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{auc:.3f}', 
             ha='center', va='bottom', fontsize=11, fontweight='bold')

# Panel B: Information Gain
ax2 = axes[1]
gains = [gain_adding_coag, gain_adding_clin]
labels = ['Adding Coag\nto Clinical', 'Adding Clinical\nto Coag']
colors_gain = ['#2E86AB', '#A23B72']
bars2 = ax2.bar(labels, gains, color=colors_gain, edgecolor='black', linewidth=1.5)
ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax2.set_ylabel('AUC Gain', fontsize=12)
ax2.set_title('Incremental Information Gain', fontsize=14, fontweight='bold')
for bar, gain in zip(bars2, gains):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f'{gain:+.3f}', 
             ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUTPUT_PREFIX}_interaction.png', dpi=300, bbox_inches='tight')
print(f"  Saved: {OUTPUT_PREFIX}_interaction.png")
plt.close()

# ============================================================================
# PART 6: EXPORT TO EXCEL
# ============================================================================
print("\n" + "="*80)
print("PART 6: EXPORTING RESULTS")
print("="*80)

with pd.ExcelWriter(f'{OUTPUT_PREFIX}_results.xlsx', engine='openpyxl') as writer:
    # Sheet 1: Metrics Summary
    all_metrics = metrics_coag + metrics_clin + metrics_full
    pd.DataFrame(all_metrics).to_excel(writer, sheet_name='Metrics_Summary', index=False)
    
    # Sheet 2: Three-Way Comparison
    comparison_data = []
    for model in get_classifiers().keys():
        comparison_data.append({
            "Model": model,
            "Coag_AUC": float(results_coag[model]['AUC']),
            "Coag_Std": float(results_coag[model]['AUC_std']),
            "Clinical_AUC": float(results_clin[model]['AUC']),
            "Clinical_Std": float(results_clin[model]['AUC_std']),
            "Full_AUC": float(results_full[model]['AUC']),
            "Full_Std": float(results_full[model]['AUC_std']),
            "Coag_vs_Clinical": float(results_coag[model]['AUC'] - results_clin[model]['AUC']),
            "Coag_vs_Full": float(results_coag[model]['AUC'] - results_full[model]['AUC']),
        })
    pd.DataFrame(comparison_data).to_excel(writer, sheet_name='ThreeWay_Comparison', index=False)
    
    # Sheet 3: Coagulation Feature Selection
    coag_export = coag_selection_df.copy()
    coag_export['RandomForest'] = coag_export['RandomForest'].apply(lambda x: f"{x*100:.1f}%")
    coag_export['MutualInfo'] = coag_export['MutualInfo'].apply(lambda x: f"{x*100:.1f}%")
    coag_export['ExtraTrees'] = coag_export['ExtraTrees'].apply(lambda x: f"{x*100:.1f}%")
    coag_export['SelectKBest'] = coag_export['SelectKBest'].apply(lambda x: f"{x*100:.1f}%")
    coag_export['Average_Probability'] = coag_export['Average_Probability'].apply(lambda x: f"{x*100:.1f}%")
    coag_export.to_excel(writer, sheet_name='Coag_FeatureSelection', index=False)
    
    # Sheet 4: Clinical Feature Selection
    clin_export = clin_selection_df.copy()
    clin_export['RandomForest'] = clin_export['RandomForest'].apply(lambda x: f"{x*100:.1f}%")
    clin_export['MutualInfo'] = clin_export['MutualInfo'].apply(lambda x: f"{x*100:.1f}%")
    clin_export['ExtraTrees'] = clin_export['ExtraTrees'].apply(lambda x: f"{x*100:.1f}%")
    clin_export['SelectKBest'] = clin_export['SelectKBest'].apply(lambda x: f"{x*100:.1f}%")
    clin_export['Average_Probability'] = clin_export['Average_Probability'].apply(lambda x: f"{x*100:.1f}%")
    clin_export.to_excel(writer, sheet_name='Clinical_FeatureSelection', index=False)
    
    # Sheet 5: Consensus Features
    consensus_df = pd.DataFrame({
        'Group': ['Coagulation'] * len(coag_consensus) + ['Clinical'] * len(clin_consensus),
        'Feature': coag_consensus + clin_consensus,
        'Threshold': [f'>={SELECTION_THRESHOLD*100:.0f}%'] * (len(coag_consensus) + len(clin_consensus))
    })
    consensus_df.to_excel(writer, sheet_name='Consensus_Features', index=False)
    
    # Sheet 6: Interaction Analysis
    interaction_df = pd.DataFrame({
        'Metric': [
            'AUC Coagulation Only',
            'AUC Clinical Only', 
            'AUC Full Dataset',
            'Expected Additive',
            'Synergy Score',
            'Gain: Adding Coag to Clinical',
            'Gain: Adding Clinical to Coag',
            'Mean Cross-Correlation',
            'Synergy Interpretation',
            'Gain Interpretation',
            'Correlation Interpretation'
        ],
        'Value': [
            f"{auc_coag:.3f}",
            f"{auc_clin:.3f}",
            f"{auc_full:.3f}",
            f"{expected_additive:.3f}",
            f"{synergy_score:+.3f}",
            f"{gain_adding_coag:+.3f}",
            f"{gain_adding_clin:+.3f}",
            f"{mean_cross_corr:.3f}",
            synergy_interpretation,
            gain_interpretation,
            corr_interpretation
        ]
    })
    interaction_df.to_excel(writer, sheet_name='Interaction_Analysis', index=False)
    
    # Sheet 7: Statistical Tests
    stats_df = pd.DataFrame({
        'Comparison': ['Coag vs Clinical', 'Coag vs Full', 'Clinical vs Full'],
        'Z_statistic': [f"{z1:.3f}" if not np.isnan(z1) else "N/A", 
                        f"{z2:.3f}" if not np.isnan(z2) else "N/A",
                        f"{z3:.3f}" if not np.isnan(z3) else "N/A"],
        'P_value': [f"{p1:.4f}" if not np.isnan(p1) else "N/A",
                    f"{p2:.4f}" if not np.isnan(p2) else "N/A",
                    f"{p3:.4f}" if not np.isnan(p3) else "N/A"],
        'Model': [best_model] * 3
    })
    stats_df.to_excel(writer, sheet_name='Statistical_Tests', index=False)
    
    # Sheet 8: Cross-Correlation Matrix
    cross_corr_df.to_excel(writer, sheet_name='CrossCorrelation_Matrix')
    
    # Sheet 9: Configuration
    config_df = pd.DataFrame({
        'Parameter': ['Input_File', 'Dataset', 'N_Patients', 'N_Coag_Features', 'N_Clinical_Features',
                     'N_Bootstrap', 'Subsample_Size', 'Selection_Threshold', 'CV_Splits', 'CV_Repeats'],
        'Value': [FILENAME, DATASET_DESCRIPTION, len(Y), len(coag_available), len(clin_available),
                 N_BOOTSTRAP, SUBSAMPLE_SIZE, SELECTION_THRESHOLD, 5, 10]
    })
    config_df.to_excel(writer, sheet_name='Configuration', index=False)

print(f"  Saved: {OUTPUT_PREFIX}_results.xlsx")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*80)
print("ANALYSIS COMPLETE - SUMMARY")
print("="*80)

print(f"\n📊 THREE-WAY AUC COMPARISON ({best_model}):")
print(f"   Coagulation Only ({len(coag_available)} features): {auc_coag:.3f}")
print(f"   Clinical Only ({len(clin_available)} features):    {auc_clin:.3f}")
print(f"   Full Dataset ({X_full.shape[1]} features):         {auc_full:.3f}")

print(f"\n📊 CONSENSUS FEATURES (Avg >= {SELECTION_THRESHOLD*100:.0f}%):")
print(f"   Coagulation: {len(coag_consensus)} features")
for i, f in enumerate(coag_consensus[:5], 1):
    prob = coag_selection_df[coag_selection_df['Feature'] == f]['Average_Probability'].values[0]
    print(f"      {i}. {f} ({prob*100:.1f}%)")
if len(coag_consensus) > 5:
    print(f"      ... and {len(coag_consensus)-5} more")

print(f"   Clinical: {len(clin_consensus)} features")
for i, f in enumerate(clin_consensus[:5], 1):
    prob = clin_selection_df[clin_selection_df['Feature'] == f]['Average_Probability'].values[0]
    print(f"      {i}. {f} ({prob*100:.1f}%)")
if len(clin_consensus) > 5:
    print(f"      ... and {len(clin_consensus)-5} more")

print(f"\n📊 INTERACTION ANALYSIS:")
print(f"   {synergy_interpretation}")
print(f"   {gain_interpretation}")

print(f"\n📁 GENERATED FILES:")
print(f"   • {OUTPUT_PREFIX}_results.xlsx")
print(f"   • {OUTPUT_PREFIX}_ROC_comparison.png")
print(f"   • {OUTPUT_PREFIX}_coag_heatmap.png")
print(f"   • {OUTPUT_PREFIX}_clinical_heatmap.png")
print(f"   • {OUTPUT_PREFIX}_interaction.png")

print("\n" + "="*80)

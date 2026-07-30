#!/usr/bin/env python3
"""
Feature Selection Analysis - 4 Methods
Random Forest, Mutual Information, Extra Trees, SelectKBest
With 1000 bootstrap iterations, 50% subsampling, 80% threshold
RTS column removed before analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.utils import resample
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

print("="*80)
print("FEATURE SELECTION ANALYSIS - 4 METHODS")
print("Random Forest | Mutual Information | Extra Trees | SelectKBest")
print("="*80)

# ========================================
# DATA LOADING AND PREPROCESSING
# ========================================
print("\n📊 Loading and preprocessing data...")

filename = DATA_DIR / "7.24.25 BME and Clinical - Correct_BME_Clinical.csv"
raw_df = pd.read_csv(filename, header=0)

# Store patient IDs and remove first column
patient_ids = raw_df.iloc[:, 0].copy()
df = raw_df.iloc[:, 1:]

# Convert to numeric (remove any asterisks or special characters)
df = df.map(lambda x: pd.to_numeric(str(x).replace('*', ''), errors='coerce'))

print(f"Initial dataset: {len(df)} patients, {df.shape[1]-1} features")
print(f"Class distribution: {(df.iloc[:, -1] == 0).sum()} Survivors, {(df.iloc[:, -1] == 1).sum()} Deceased")

# Remove RTS column BEFORE imputation
if 'rts' in df.columns:
    print(f"\n🔧 Removing 'rts' column as requested...")
    df = df.drop(columns=['rts'])
    print(f"Dataset after RTS removal: {df.shape[1]-1} features")
else:
    print("\n⚠️  Warning: 'rts' column not found in dataset")

# Impute missing data
print("\n📊 Imputing missing data using IterativeImputer...")
imputer = IterativeImputer(max_iter=5, random_state=42)
df_imputed = pd.DataFrame(
    imputer.fit_transform(df),
    columns=df.columns,
    index=df.index
)

# Separate features and target
X = df_imputed.iloc[:, :-1]
y = df_imputed.iloc[:, -1]
feature_names = X.columns.tolist()

print(f"\n✓ Preprocessing complete")
print(f"  Features: {len(feature_names)}")
print(f"  Samples: {len(X)}")
print(f"  Target: {(y == 0).sum()} survivors, {(y == 1).sum()} deceased")

# ========================================
# CONFIGURATION
# ========================================
N_BOOTSTRAP = 1000
SUBSAMPLE_SIZE = 0.5
SELECTION_THRESHOLD = 0.75

print("\n" + "="*80)
print("STABILITY SELECTION CONFIGURATION")
print("="*80)
print(f"Bootstrap iterations: {N_BOOTSTRAP}")
print(f"Subsample size: {int(SUBSAMPLE_SIZE * len(X))} patients ({SUBSAMPLE_SIZE*100:.0f}%)")
print(f"Selection threshold: {SELECTION_THRESHOLD*100:.0f}%")
print(f"Random seed: 42 (reproducibility)")
print(f"\nMethods: 4 complementary algorithms")
print("  1. Random Forest - Tree-based, non-linear")
print("  2. Mutual Information - Information-theoretic")
print("  3. Extra Trees - Randomized trees")
print("  4. SelectKBest - Univariate statistical")

# Initialize storage
all_selections = {}
all_importance_distributions = {}

# ========================================
# METHOD 1: RANDOM FOREST
# ========================================
print("\n" + "="*80)
print("METHOD 1: RANDOM FOREST")
print("="*80)

rf_selections = np.zeros((N_BOOTSTRAP, len(feature_names)))
rf_importance_distributions = np.zeros((N_BOOTSTRAP, len(feature_names)))

for i in range(N_BOOTSTRAP):
    if (i + 1) % 100 == 0:
        print(f"  Progress: {i+1}/{N_BOOTSTRAP} iterations...")
    
    # Bootstrap subsample with stratification
    indices = resample(range(len(X)), n_samples=int(SUBSAMPLE_SIZE * len(X)), 
                      random_state=42+i, stratify=y)
    X_boot = X.iloc[indices]
    y_boot = y.iloc[indices]
    
    # Fit Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, 
                                min_samples_leaf=2, random_state=42+i, n_jobs=-1)
    rf.fit(X_boot, y_boot)
    
    # Get feature importances
    importances = rf.feature_importances_
    rf_importance_distributions[i, :] = importances
    
    # Select features with importance >= median
    threshold = np.median(importances)
    rf_selections[i, :] = (importances >= threshold).astype(int)

rf_probs = rf_selections.mean(axis=0)
all_selections['RandomForest'] = rf_selections
all_importance_distributions['RandomForest'] = rf_importance_distributions

print(f"✓ Random Forest complete: {(rf_probs >= SELECTION_THRESHOLD).sum()} features selected at ≥{SELECTION_THRESHOLD*100:.0f}%")

# ========================================
# METHOD 2: MUTUAL INFORMATION
# ========================================
print("\n" + "="*80)
print("METHOD 2: MUTUAL INFORMATION")
print("="*80)

mi_selections = np.zeros((N_BOOTSTRAP, len(feature_names)))
mi_score_distributions = np.zeros((N_BOOTSTRAP, len(feature_names)))

for i in range(N_BOOTSTRAP):
    if (i + 1) % 100 == 0:
        print(f"  Progress: {i+1}/{N_BOOTSTRAP} iterations...")
    
    # Bootstrap subsample with stratification
    indices = resample(range(len(X)), n_samples=int(SUBSAMPLE_SIZE * len(X)), 
                      random_state=42+i, stratify=y)
    X_boot = X.iloc[indices]
    y_boot = y.iloc[indices]
    
    # Calculate mutual information scores
    mi_scores = mutual_info_classif(X_boot, y_boot, random_state=42+i)
    mi_score_distributions[i, :] = mi_scores
    
    # Select features with MI score >= median
    threshold = np.median(mi_scores)
    mi_selections[i, :] = (mi_scores >= threshold).astype(int)

mi_probs = mi_selections.mean(axis=0)
all_selections['MutualInfo'] = mi_selections
all_importance_distributions['MutualInfo'] = mi_score_distributions

print(f"✓ Mutual Information complete: {(mi_probs >= SELECTION_THRESHOLD).sum()} features selected at ≥{SELECTION_THRESHOLD*100:.0f}%")

# ========================================
# METHOD 3: EXTRA TREES
# ========================================
print("\n" + "="*80)
print("METHOD 3: EXTRA TREES")
print("="*80)

et_selections = np.zeros((N_BOOTSTRAP, len(feature_names)))
et_importance_distributions = np.zeros((N_BOOTSTRAP, len(feature_names)))

for i in range(N_BOOTSTRAP):
    if (i + 1) % 100 == 0:
        print(f"  Progress: {i+1}/{N_BOOTSTRAP} iterations...")
    
    # Bootstrap subsample with stratification
    indices = resample(range(len(X)), n_samples=int(SUBSAMPLE_SIZE * len(X)), 
                      random_state=42+i, stratify=y)
    X_boot = X.iloc[indices]
    y_boot = y.iloc[indices]
    
    # Fit Extra Trees
    et = ExtraTreesClassifier(n_estimators=100, max_depth=5, 
                             min_samples_leaf=2, random_state=42+i, n_jobs=-1)
    et.fit(X_boot, y_boot)
    
    # Get feature importances
    importances = et.feature_importances_
    et_importance_distributions[i, :] = importances
    
    # Select features with importance >= median
    threshold = np.median(importances)
    et_selections[i, :] = (importances >= threshold).astype(int)

et_probs = et_selections.mean(axis=0)
all_selections['ExtraTrees'] = et_selections
all_importance_distributions['ExtraTrees'] = et_importance_distributions

print(f"✓ Extra Trees complete: {(et_probs >= SELECTION_THRESHOLD).sum()} features selected at ≥{SELECTION_THRESHOLD*100:.0f}%")

# ========================================
# METHOD 4: SELECTKBEST
# ========================================
print("\n" + "="*80)
print("METHOD 4: SELECTKBEST (F-CLASSIF)")
print("="*80)

skb_selections = np.zeros((N_BOOTSTRAP, len(feature_names)))
skb_score_distributions = np.zeros((N_BOOTSTRAP, len(feature_names)))

# Select top 50% of features
k = max(1, len(feature_names) // 2)

for i in range(N_BOOTSTRAP):
    if (i + 1) % 100 == 0:
        print(f"  Progress: {i+1}/{N_BOOTSTRAP} iterations...")
    
    # Bootstrap subsample with stratification
    indices = resample(range(len(X)), n_samples=int(SUBSAMPLE_SIZE * len(X)), 
                      random_state=42+i, stratify=y)
    X_boot = X.iloc[indices]
    y_boot = y.iloc[indices]
    
    # Apply SelectKBest
    selector = SelectKBest(f_classif, k=k)
    selector.fit(X_boot, y_boot)
    
    # Store scores and selections
    skb_score_distributions[i, :] = selector.scores_
    skb_selections[i, :] = selector.get_support().astype(int)

skb_probs = skb_selections.mean(axis=0)
all_selections['SelectKBest'] = skb_selections
all_importance_distributions['SelectKBest'] = skb_score_distributions

print(f"✓ SelectKBest complete: {(skb_probs >= SELECTION_THRESHOLD).sum()} features selected at ≥{SELECTION_THRESHOLD*100:.0f}%")

# ========================================
# CONSENSUS ANALYSIS
# ========================================
print("\n" + "="*80)
print("CONSENSUS ANALYSIS ACROSS 4 METHODS")
print("="*80)

# Calculate selection probabilities for all methods
all_probs = pd.DataFrame({
    'Feature': feature_names,
    'RandomForest': rf_probs,
    'MutualInfo': mi_probs,
    'ExtraTrees': et_probs,
    'SelectKBest': skb_probs
})

# Count methods where feature was selected at ≥80%
all_probs['N_Methods_Selected'] = (all_probs[['RandomForest', 'MutualInfo', 'ExtraTrees', 'SelectKBest']] >= SELECTION_THRESHOLD).sum(axis=1)
all_probs['Average_Probability'] = all_probs[['RandomForest', 'MutualInfo', 'ExtraTrees', 'SelectKBest']].mean(axis=1)

# Define consensus levels
all_probs['Strong_Consensus'] = all_probs['N_Methods_Selected'] >= 4  # All 4 methods
all_probs['Moderate_Consensus'] = all_probs['N_Methods_Selected'] >= 3  # 3+ methods
all_probs['Weak_Consensus'] = all_probs['N_Methods_Selected'] >= 2  # 2+ methods

# Sort by N_Methods_Selected and Average_Probability
all_probs = all_probs.sort_values(['N_Methods_Selected', 'Average_Probability'], ascending=[False, False])

# Get consensus feature lists
strong_consensus_features = all_probs[all_probs['Strong_Consensus']]['Feature'].tolist()
moderate_consensus_features = all_probs[all_probs['Moderate_Consensus']]['Feature'].tolist()
weak_consensus_features = all_probs[all_probs['Weak_Consensus']]['Feature'].tolist()

print(f"\n{'='*80}")
print(f"CONSENSUS RESULTS")
print(f"{'='*80}")
print(f"Strong Consensus (≥80% in 4/4 methods): {len(strong_consensus_features)} features")
print(f"Moderate Consensus (≥80% in ≥3/4 methods): {len(moderate_consensus_features)} features")
print(f"Weak Consensus (≥80% in ≥2/4 methods): {len(weak_consensus_features)} features")

# ========================================
# DETAILED RESULTS TABLE
# ========================================
print("\n" + "="*80)
print("DETAILED RESULTS: TOP 20 FEATURES")
print("="*80)
print(f"{'Feature':<40} {'RandFor':<8} {'MutInfo':<8} {'ExTree':<8} {'SelKBst':<8} {'#Sel':<6} {'Consensus'}")
print("─"*110)

for idx, row in all_probs.head(20).iterrows():
    consensus_label = ""
    if row['Strong_Consensus']:
        consensus_label = "STRONG ★★★★"
    elif row['Moderate_Consensus']:
        consensus_label = "MODERATE ★★★"
    elif row['Weak_Consensus']:
        consensus_label = "WEAK ★★"
    
    print(f"{row['Feature']:<40} "
          f"{row['RandomForest']*100:>5.1f}%  "
          f"{row['MutualInfo']*100:>5.1f}%  "
          f"{row['ExtraTrees']*100:>5.1f}%  "
          f"{row['SelectKBest']*100:>5.1f}%  "
          f"{int(row['N_Methods_Selected']):>4}    "
          f"{consensus_label}")

# ========================================
# EPV-GUIDED FINAL SELECTION
# ========================================
print("\n" + "="*80)
print("EPV-GUIDED FINAL SELECTION")
print("="*80)

N_PATIENTS = len(X)
N_EVENTS = int((y == 1).sum())
TARGET_EPV = 3.0
MAX_FEATURES = int(N_EVENTS / TARGET_EPV)

print(f"\nSample size constraints:")
print(f"  Total patients: {N_PATIENTS}")
print(f"  Events (deaths): {N_EVENTS}")
print(f"  Target EPV: ≥{TARGET_EPV}")
print(f"  Maximum features: {MAX_FEATURES}")

# Decision logic for final feature selection
if len(strong_consensus_features) > 0 and len(strong_consensus_features) <= MAX_FEATURES:
    FINAL_FEATURES = strong_consensus_features
    selection_method = "Strong Consensus (4/4 methods)"
elif len(moderate_consensus_features) > 0 and len(moderate_consensus_features) <= MAX_FEATURES:
    FINAL_FEATURES = moderate_consensus_features
    selection_method = "Moderate Consensus (≥3/4 methods)"
elif len(weak_consensus_features) > 0 and len(weak_consensus_features) <= MAX_FEATURES:
    FINAL_FEATURES = weak_consensus_features
    selection_method = "Weak Consensus (≥2/4 methods)"
else:
    # If still too many, take top by average probability
    FINAL_FEATURES = all_probs.nlargest(MAX_FEATURES, 'Average_Probability')['Feature'].tolist()
    selection_method = f"Top {MAX_FEATURES} by average stability (EPV-guided)"

FINAL_EPV = N_EVENTS / len(FINAL_FEATURES)

print(f"\n{'='*80}")
print(f"FINAL SELECTED FEATURES: {len(FINAL_FEATURES)}")
print(f"Selection Method: {selection_method}")
print(f"Events per Variable (EPV): {FINAL_EPV:.2f}")
print(f"{'='*80}")

for i, feat in enumerate(FINAL_FEATURES, 1):
    feat_data = all_probs[all_probs['Feature'] == feat].iloc[0]
    n_methods = int(feat_data['N_Methods_Selected'])
    avg_prob = feat_data['Average_Probability']
    print(f"{i}. {feat:<45} ({n_methods}/4 methods, {avg_prob*100:.1f}% avg)")

# ========================================
# VISUALIZATIONS
# ========================================
print("\n📊 Creating visualizations...")

# Figure 1: Heatmap of selection across all methods
fig, axes = plt.subplots(2, 1, figsize=(14, 12))

# Top panel: Selection probability heatmap for top 20 features
ax1 = axes[0]
top20_features = all_probs.head(20)['Feature'].tolist()
heatmap_data = all_probs[all_probs['Feature'].isin(top20_features)][
    ['Feature', 'RandomForest', 'MutualInfo', 'ExtraTrees', 'SelectKBest']
].set_index('Feature')

sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='YlGnBu', 
           cbar_kws={'label': 'Selection Probability'}, ax=ax1,
           linewidths=0.5, linecolor='gray')
ax1.set_title('Selection Probability Heatmap: Top 20 Features Across 4 Methods', 
             fontsize=14, fontweight='bold', pad=15)
ax1.set_xlabel('Method', fontsize=12, fontweight='bold')
ax1.set_ylabel('Feature', fontsize=12, fontweight='bold')

# Add threshold line indicating final features
if len(FINAL_FEATURES) <= 20:
    ax1.axhline(y=len(FINAL_FEATURES), color='red', linestyle='--', linewidth=3, 
               label=f'Final {len(FINAL_FEATURES)} features')
    ax1.legend(loc='upper right')

# Bottom panel: Number of methods selecting each feature
ax2 = axes[1]
top20_counts = all_probs.head(20)
colors_consensus = ['#2E7D32' if x >= 4 else '#FB8C00' if x >= 3 else '#1976D2' if x >= 2 else '#C7C7C7' 
                   for x in top20_counts['N_Methods_Selected']]

bars = ax2.barh(range(len(top20_counts)), top20_counts['N_Methods_Selected'], 
               color=colors_consensus, edgecolor='black', linewidth=1.5)
ax2.set_yticks(range(len(top20_counts)))
ax2.set_yticklabels(top20_counts['Feature'], fontsize=10)
ax2.set_xlabel('Number of Methods Selecting Feature (at ≥80%)', fontsize=12, fontweight='bold')
ax2.set_title('Consensus Strength: Top 20 Features', fontsize=14, fontweight='bold', pad=15)
ax2.set_xlim(0, 4.5)
ax2.axvline(x=4, color='#2E7D32', linestyle='--', linewidth=2, label='Strong (4/4)', alpha=0.7)
ax2.axvline(x=3, color='#FB8C00', linestyle='--', linewidth=2, label='Moderate (3/4)', alpha=0.7)
ax2.axvline(x=2, color='#1976D2', linestyle='--', linewidth=2, label='Weak (2/4)', alpha=0.7)
ax2.legend(loc='lower right', fontsize=10)
ax2.grid(axis='x', alpha=0.3)

# Add value labels
for i, (bar, val) in enumerate(zip(bars, top20_counts['N_Methods_Selected'])):
    ax2.text(val + 0.1, bar.get_y() + bar.get_height()/2, 
            f'{int(val)}/4', va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('feature_selection_4methods_heatmap.png', dpi=300, bbox_inches='tight')
print("   ✓ Saved: feature_selection_4methods_heatmap.png")
plt.close()

# Figure 2: Method agreement visualization for final features
if len(FINAL_FEATURES) > 0:
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create grouped bar chart for final features
    final_features_data = all_probs[all_probs['Feature'].isin(FINAL_FEATURES)]
    x = np.arange(len(final_features_data))
    width = 0.2
    
    methods = ['RandomForest', 'MutualInfo', 'ExtraTrees', 'SelectKBest']
    colors_methods = ['#43A047', '#E53935', '#FB8C00', '#1E88E5']
    
    for i, (method, color) in enumerate(zip(methods, colors_methods)):
        values = final_features_data[method].values
        bars = ax.bar(x + i*width - 1.5*width, values, width, label=method, 
                     color=color, alpha=0.8, edgecolor='black', linewidth=1)
    
    ax.set_ylabel('Selection Probability', fontsize=12, fontweight='bold')
    ax.set_title(f'Method Agreement for {len(FINAL_FEATURES)} Selected Features', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(final_features_data['Feature'], rotation=45, ha='right', fontsize=10)
    ax.axhline(y=SELECTION_THRESHOLD, color='red', linestyle='--', linewidth=2, 
              label=f'{SELECTION_THRESHOLD*100:.0f}% Threshold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.savefig('feature_selection_4methods_agreement.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: feature_selection_4methods_agreement.png")
    plt.close()

# ========================================
# EXPORT RESULTS
# ========================================
print("\n📁 Exporting results to Excel...")

with pd.ExcelWriter('feature_selection_4methods_results.xlsx', engine='openpyxl') as writer:
    # Sheet 1: Final selected features
    final_df = all_probs[all_probs['Feature'].isin(FINAL_FEATURES)].copy()
    final_df['Rank'] = range(1, len(final_df) + 1)
    final_df = final_df[['Rank', 'Feature', 'N_Methods_Selected', 'Average_Probability',
                         'RandomForest', 'MutualInfo', 'ExtraTrees', 'SelectKBest',
                         'Strong_Consensus', 'Moderate_Consensus', 'Weak_Consensus']]
    final_df.to_excel(writer, sheet_name='Final_Features', index=False)
    
    # Sheet 2: All features ranked
    all_ranked = all_probs.copy()
    all_ranked['Rank'] = range(1, len(all_ranked) + 1)
    all_ranked = all_ranked[['Rank', 'Feature', 'N_Methods_Selected', 'Average_Probability',
                            'RandomForest', 'MutualInfo', 'ExtraTrees', 'SelectKBest',
                            'Strong_Consensus', 'Moderate_Consensus', 'Weak_Consensus']]
    all_ranked.to_excel(writer, sheet_name='All_Features_Ranked', index=False)
    
    # Sheet 3: Consensus summaries
    consensus_summary = pd.DataFrame({
        'Consensus_Level': ['Strong (4/4 methods)', 'Moderate (≥3/4 methods)', 'Weak (≥2/4 methods)'],
        'N_Features': [len(strong_consensus_features), len(moderate_consensus_features), 
                      len(weak_consensus_features)],
        'Feature_List': [', '.join(strong_consensus_features), 
                        ', '.join(moderate_consensus_features),
                        ', '.join(weak_consensus_features)]
    })
    consensus_summary.to_excel(writer, sheet_name='Consensus_Summary', index=False)
    
    # Sheet 4: Method comparison
    method_comparison = pd.DataFrame({
        'Method': ['Random Forest', 'Mutual Information', 'Extra Trees', 'SelectKBest'],
        'Type': ['Tree-based', 'Information-theoretic', 'Randomized trees', 'Univariate statistical'],
        'Features_Selected_80pct': [
            (rf_probs >= 0.8).sum(),
            (mi_probs >= 0.8).sum(),
            (et_probs >= 0.8).sum(),
            (skb_probs >= 0.8).sum()
        ],
        'Key_Strength': [
            'Non-linear interactions, robust',
            'Information content, handles non-linear',
            'Extremely randomized, less overfitting',
            'Fast, univariate filter method'
        ]
    })
    method_comparison.to_excel(writer, sheet_name='Method_Comparison', index=False)
    
    # Sheet 5: Parameters
    params_df = pd.DataFrame({
        'Parameter': ['N_Bootstrap', 'Subsample_Size', 'Selection_Threshold', 
                     'N_Methods', 'N_Final_Features', 'Final_EPV', 'Selection_Method',
                     'RTS_Removed'],
        'Value': [N_BOOTSTRAP, SUBSAMPLE_SIZE, SELECTION_THRESHOLD, 
                 4, len(FINAL_FEATURES), f'{FINAL_EPV:.2f}', selection_method, 'Yes']
    })
    params_df.to_excel(writer, sheet_name='Parameters', index=False)

print("   ✓ Saved: feature_selection_4methods_results.xlsx")

# Save feature lists
with open('final_selected_features_4methods.txt', 'w') as f:
    f.write("FINAL SELECTED FEATURES (4-Method Stability Selection)\n")
    f.write("="*70 + "\n\n")
    f.write(f"Selection Method: {selection_method}\n")
    f.write(f"Number of Features: {len(FINAL_FEATURES)}\n")
    f.write(f"Events per Variable (EPV): {FINAL_EPV:.2f}\n")
    f.write(f"RTS Column: REMOVED before analysis\n\n")
    f.write("Configuration:\n")
    f.write(f"  Bootstrap iterations: {N_BOOTSTRAP}\n")
    f.write(f"  Subsample size: {SUBSAMPLE_SIZE*100:.0f}%\n")
    f.write(f"  Selection threshold: {SELECTION_THRESHOLD*100:.0f}%\n\n")
    f.write("Features:\n")
    for i, feat in enumerate(FINAL_FEATURES, 1):
        feat_data = all_probs[all_probs['Feature'] == feat].iloc[0]
        n_methods = int(feat_data['N_Methods_Selected'])
        avg_prob = feat_data['Average_Probability']
        f.write(f"{i}. {feat} ({n_methods}/4 methods, {avg_prob*100:.1f}% avg stability)\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("Individual Method Selection Probabilities:\n\n")
    for i, feat in enumerate(FINAL_FEATURES, 1):
        feat_data = all_probs[all_probs['Feature'] == feat].iloc[0]
        f.write(f"{i}. {feat}\n")
        f.write(f"   Random Forest:      {feat_data['RandomForest']*100:>5.1f}%\n")
        f.write(f"   Mutual Information: {feat_data['MutualInfo']*100:>5.1f}%\n")
        f.write(f"   Extra Trees:        {feat_data['ExtraTrees']*100:>5.1f}%\n")
        f.write(f"   SelectKBest:        {feat_data['SelectKBest']*100:>5.1f}%\n\n")

print("   ✓ Saved: final_selected_features_4methods.txt")

print("\n" + "="*80)
print("✅ 4-METHOD STABILITY SELECTION COMPLETE")
print("="*80)
print(f"\nSelected {len(FINAL_FEATURES)} features ({selection_method})")
print(f"Events per Variable (EPV): {FINAL_EPV:.2f}")
print(f"\nGenerated files:")
print("  • feature_selection_4methods_results.xlsx")
print("  • feature_selection_4methods_heatmap.png")
print("  • feature_selection_4methods_agreement.png")
print("  • final_selected_features_4methods.txt")
print("\n" + "="*80)

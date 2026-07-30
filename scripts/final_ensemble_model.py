#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final Ensemble Model for Mortality Prediction
==============================================
Combines Logistic Regression (L2) and Elastic Net on 6-feature biomarker set:
- GCS (Glasgow Coma Scale)
- PTT (Partial Thromboplastin Time)
- D-dimer Concentration
- ISS (Injury Severity Score)
- Clotting Rate
- Fibrinogen

Based on stability selection results showing these models achieved:
- Logistic Regression (L2): AUC 0.976
- Elastic Net: AUC 0.970
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
from pathlib import Path
import joblib
warnings.filterwarnings('ignore')

# Sklearn imports
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    RepeatedStratifiedKFold, cross_val_predict, 
    StratifiedKFold, train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, roc_curve, average_precision_score,
    precision_recall_curve, confusion_matrix, classification_report,
    accuracy_score, f1_score, brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# ============================================================================
# ENSEMBLE MODEL CLASS
# ============================================================================
class LinearEnsembleModel:
    """
    Ensemble combining Logistic Regression (L2) and Elastic Net
    for robust mortality prediction with interpretable coefficients.
    """
    
    def __init__(self, weights=None):
        """
        Initialize ensemble model.
        
        Parameters:
        -----------
        weights : dict, optional
            Weights for each model in ensemble. Default is equal weighting.
            Example: {'LogisticRegression': 0.5, 'ElasticNet': 0.5}
        """
        self.weights = weights or {'LogisticRegression': 0.5, 'ElasticNet': 0.5}
        
        # Logistic Regression (L2/Ridge) - matches ml_paper_local.py settings
        self.lr_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty='l2',
                C=1.0,
                max_iter=1000,
                random_state=42,
                solver='lbfgs'
            ))
        ])
        
        # Elastic Net - matches ml_paper_local.py settings
        self.en_pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                penalty='elasticnet',
                l1_ratio=0.5,
                C=1.0,
                solver='saga',
                max_iter=2000,
                random_state=42
            ))
        ])
        
        self.is_fitted = False
        self.feature_names = None
        
    def fit(self, X, y):
        """Fit both models on training data."""
        self.feature_names = X.columns.tolist() if hasattr(X, 'columns') else None
        self.lr_pipeline.fit(X, y)
        self.en_pipeline.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict_proba(self, X):
        """
        Get ensemble probability predictions.
        Returns weighted average of both models' probabilities.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before calling predict_proba")
        
        lr_proba = self.lr_pipeline.predict_proba(X)[:, 1]
        en_proba = self.en_pipeline.predict_proba(X)[:, 1]
        
        # Weighted average
        ensemble_proba = (
            self.weights['LogisticRegression'] * lr_proba +
            self.weights['ElasticNet'] * en_proba
        )
        
        # Return in sklearn format (2D array with [prob_class_0, prob_class_1])
        return np.column_stack([1 - ensemble_proba, ensemble_proba])
    
    def predict(self, X, threshold=0.5):
        """Get class predictions at specified threshold."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)
    
    def get_coefficients(self):
        """
        Get coefficients from both models with interpretations.
        Returns DataFrame with coefficients and odds ratios.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting coefficients")
        
        lr_coef = self.lr_pipeline.named_steps['clf'].coef_[0]
        en_coef = self.en_pipeline.named_steps['clf'].coef_[0]
        
        # Average coefficients for ensemble interpretation
        avg_coef = (lr_coef + en_coef) / 2
        
        coef_df = pd.DataFrame({
            'Feature': self.feature_names,
            'LR_Coefficient': lr_coef,
            'EN_Coefficient': en_coef,
            'Ensemble_Avg_Coefficient': avg_coef,
            'LR_Odds_Ratio': np.exp(lr_coef),
            'EN_Odds_Ratio': np.exp(en_coef),
            'Ensemble_Odds_Ratio': np.exp(avg_coef)
        })
        
        return coef_df.sort_values('Ensemble_Avg_Coefficient', ascending=False, key=abs)
    
    def get_individual_predictions(self, X):
        """Get predictions from each individual model for analysis."""
        lr_proba = self.lr_pipeline.predict_proba(X)[:, 1]
        en_proba = self.en_pipeline.predict_proba(X)[:, 1]
        ensemble_proba = self.predict_proba(X)[:, 1]
        
        return {
            'LogisticRegression': lr_proba,
            'ElasticNet': en_proba,
            'Ensemble': ensemble_proba
        }


# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================
def load_and_preprocess_data(filepath):
    """Load CSV and preprocess for modeling."""
    print("="*80)
    print("DATA LOADING AND PREPROCESSING")
    print("="*80)
    
    # Load data
    raw_df = pd.read_csv(filepath, header=0)
    print(f"\n📊 Loaded: {filepath}")
    print(f"   Shape: {raw_df.shape}")
    
    # Preserve patient IDs
    patient_ids = raw_df.iloc[:, 0].copy()
    df = raw_df.iloc[:, 1:]
    
    # Convert to numeric
    df = df.apply(lambda x: pd.to_numeric(str(x).replace('*', ''), errors='coerce') 
                  if isinstance(x, str) else x)
    
    # Check for missing values
    missing_count = df.isna().sum().sum()
    if missing_count > 0:
        print(f"\n⚠️  Found {missing_count} missing values - applying imputation...")
        imputer = IterativeImputer(max_iter=5, random_state=42)
        df_imputed = pd.DataFrame(
            imputer.fit_transform(df),
            columns=df.columns,
            index=df.index
        ).round(3)
    else:
        print("\n✅ No missing values found")
        df_imputed = df
    
    # Separate features and target
    X = df_imputed.iloc[:, :-1]
    y = df_imputed.iloc[:, -1]
    
    print(f"\n📋 Dataset Summary:")
    print(f"   Features: {list(X.columns)}")
    print(f"   Total samples: {len(X)}")
    print(f"   Survivors (0): {(y == 0).sum()} ({(y == 0).mean()*100:.1f}%)")
    print(f"   Deceased (1): {(y == 1).sum()} ({(y == 1).mean()*100:.1f}%)")
    
    return X, y, patient_ids, df_imputed


# ============================================================================
# CROSS-VALIDATION EVALUATION
# ============================================================================
def evaluate_ensemble_cv(model, X, y, n_splits=5, n_repeats=10):
    """
    Comprehensive cross-validation evaluation of ensemble model.
    """
    print("\n" + "="*80)
    print("CROSS-VALIDATION EVALUATION")
    print("="*80)
    print(f"Configuration: {n_splits}-fold CV × {n_repeats} repeats = {n_splits*n_repeats} iterations")
    
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    
    # Storage for metrics
    all_y_true = []
    all_y_prob_lr = []
    all_y_prob_en = []
    all_y_prob_ensemble = []
    
    metrics_per_repeat = {
        'repeat': [], 'fold': [],
        'auc_lr': [], 'auc_en': [], 'auc_ensemble': [],
        'prauc_lr': [], 'prauc_en': [], 'prauc_ensemble': [],
        'brier_lr': [], 'brier_en': [], 'brier_ensemble': []
    }
    
    fold_idx = 0
    for repeat_num in range(n_repeats):
        for fold_num in range(n_splits):
            train_idx, test_idx = list(cv.split(X, y))[fold_idx]
            
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # Fit model
            model.fit(X_train, y_train)
            
            # Get predictions
            preds = model.get_individual_predictions(X_test)
            
            # Store for pooled analysis
            all_y_true.extend(y_test.values)
            all_y_prob_lr.extend(preds['LogisticRegression'])
            all_y_prob_en.extend(preds['ElasticNet'])
            all_y_prob_ensemble.extend(preds['Ensemble'])
            
            # Calculate fold metrics
            metrics_per_repeat['repeat'].append(repeat_num + 1)
            metrics_per_repeat['fold'].append(fold_num + 1)
            
            for name, probs in preds.items():
                key_suffix = name.lower().replace('logisticregression', 'lr').replace('elasticnet', 'en')
                metrics_per_repeat[f'auc_{key_suffix}'].append(roc_auc_score(y_test, probs))
                metrics_per_repeat[f'prauc_{key_suffix}'].append(average_precision_score(y_test, probs))
                metrics_per_repeat[f'brier_{key_suffix}'].append(brier_score_loss(y_test, probs))
            
            fold_idx += 1
    
    # Convert to numpy arrays
    all_y_true = np.array(all_y_true)
    all_y_prob_lr = np.array(all_y_prob_lr)
    all_y_prob_en = np.array(all_y_prob_en)
    all_y_prob_ensemble = np.array(all_y_prob_ensemble)
    
    # Convert metrics to DataFrame
    metrics_df = pd.DataFrame(metrics_per_repeat)
    
    # Aggregate by repeat (average 5 folds per repeat)
    repeat_metrics = metrics_df.groupby('repeat').mean().reset_index()
    
    # Calculate summary statistics
    print("\n" + "-"*80)
    print("PERFORMANCE SUMMARY (Mean ± Std across 10 repeats)")
    print("-"*80)
    
    results = {}
    for model_name, suffix in [('Logistic Regression (L2)', 'lr'), 
                                ('Elastic Net', 'en'), 
                                ('ENSEMBLE', 'ensemble')]:
        auc_mean = repeat_metrics[f'auc_{suffix}'].mean()
        auc_std = repeat_metrics[f'auc_{suffix}'].std()
        prauc_mean = repeat_metrics[f'prauc_{suffix}'].mean()
        prauc_std = repeat_metrics[f'prauc_{suffix}'].std()
        brier_mean = repeat_metrics[f'brier_{suffix}'].mean()
        brier_std = repeat_metrics[f'brier_{suffix}'].std()
        
        marker = "★" if suffix == 'ensemble' else " "
        print(f"\n{marker} {model_name}:")
        print(f"   AUROC:   {auc_mean:.3f} ± {auc_std:.3f}")
        print(f"   PR-AUC:  {prauc_mean:.3f} ± {prauc_std:.3f}")
        print(f"   Brier:   {brier_mean:.3f} ± {brier_std:.3f}")
        
        results[model_name] = {
            'auc_mean': auc_mean, 'auc_std': auc_std,
            'prauc_mean': prauc_mean, 'prauc_std': prauc_std,
            'brier_mean': brier_mean, 'brier_std': brier_std
        }
    
    return {
        'pooled': {
            'y_true': all_y_true,
            'y_prob_lr': all_y_prob_lr,
            'y_prob_en': all_y_prob_en,
            'y_prob_ensemble': all_y_prob_ensemble
        },
        'metrics_df': metrics_df,
        'repeat_metrics': repeat_metrics,
        'summary': results
    }


# ============================================================================
# VISUALIZATION
# ============================================================================
def create_visualizations(cv_results, model, X, y, output_prefix='ensemble'):
    """Generate publication-quality visualizations."""
    print("\n" + "="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract pooled predictions
    y_true = cv_results['pooled']['y_true']
    y_prob_lr = cv_results['pooled']['y_prob_lr']
    y_prob_en = cv_results['pooled']['y_prob_en']
    y_prob_ensemble = cv_results['pooled']['y_prob_ensemble']
    
    # Color scheme
    colors = {
        'lr': '#1E88E5',      # Blue
        'en': '#43A047',      # Green
        'ensemble': '#E53935' # Red
    }
    
    # Figure 1: ROC Curves Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # ROC Curves
    ax1 = axes[0]
    for name, probs, color in [
        ('Logistic Regression (L2)', y_prob_lr, colors['lr']),
        ('Elastic Net', y_prob_en, colors['en']),
        ('ENSEMBLE', y_prob_ensemble, colors['ensemble'])
    ]:
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        lw = 3 if name == 'ENSEMBLE' else 2
        ax1.plot(fpr, tpr, color=color, lw=lw, label=f'{name} (AUC = {auc:.3f})')
    
    ax1.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random (AUC = 0.500)')
    ax1.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax1.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax1.set_title('ROC Curves: Ensemble vs Individual Models', fontsize=14, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])
    
    # Precision-Recall Curves
    ax2 = axes[1]
    for name, probs, color in [
        ('Logistic Regression (L2)', y_prob_lr, colors['lr']),
        ('Elastic Net', y_prob_en, colors['en']),
        ('ENSEMBLE', y_prob_ensemble, colors['ensemble'])
    ]:
        precision, recall, _ = precision_recall_curve(y_true, probs)
        prauc = average_precision_score(y_true, probs)
        lw = 3 if name == 'ENSEMBLE' else 2
        ax2.plot(recall, precision, color=color, lw=lw, label=f'{name} (PR-AUC = {prauc:.3f})')
    
    # Baseline (proportion of positive class)
    baseline = y_true.mean()
    ax2.axhline(y=baseline, color='gray', linestyle='--', lw=1.5, label=f'Baseline ({baseline:.2f})')
    ax2.set_xlabel('Recall', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Precision', fontsize=12, fontweight='bold')
    ax2.set_title('Precision-Recall Curves', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{output_prefix}_ROC_PR_curves.png', dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: {output_prefix}_ROC_PR_curves.png")
    plt.close()
    
    # Figure 2: Calibration Curves
    fig, ax = plt.subplots(figsize=(8, 8))
    
    for name, probs, color in [
        ('Logistic Regression (L2)', y_prob_lr, colors['lr']),
        ('Elastic Net', y_prob_en, colors['en']),
        ('ENSEMBLE', y_prob_ensemble, colors['ensemble'])
    ]:
        fraction_positives, mean_predicted = calibration_curve(y_true, probs, n_bins=8)
        lw = 3 if name == 'ENSEMBLE' else 2
        ax.plot(mean_predicted, fraction_positives, 's-', color=color, lw=lw, label=name, markersize=8)
    
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Perfectly Calibrated')
    ax.set_xlabel('Mean Predicted Probability', fontsize=12, fontweight='bold')
    ax.set_ylabel('Fraction of Positives', fontsize=12, fontweight='bold')
    ax.set_title('Calibration Curves', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{output_prefix}_calibration_curves.png', dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: {output_prefix}_calibration_curves.png")
    plt.close()
    
    # Figure 3: Feature Coefficients (Odds Ratios)
    model.fit(X, y)  # Fit on full data for coefficient display
    coef_df = model.get_coefficients()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(coef_df))
    width = 0.25
    
    ax.barh(x - width, coef_df['LR_Odds_Ratio'], width, label='Logistic Regression', 
            color=colors['lr'], alpha=0.8, edgecolor='black')
    ax.barh(x, coef_df['EN_Odds_Ratio'], width, label='Elastic Net', 
            color=colors['en'], alpha=0.8, edgecolor='black')
    ax.barh(x + width, coef_df['Ensemble_Odds_Ratio'], width, label='Ensemble Average', 
            color=colors['ensemble'], alpha=0.8, edgecolor='black')
    
    ax.axvline(x=1, color='black', linestyle='--', lw=2, label='OR = 1 (No Effect)')
    ax.set_yticks(x)
    ax.set_yticklabels(coef_df['Feature'], fontsize=11)
    ax.set_xlabel('Odds Ratio (per 1-unit increase)', fontsize=12, fontweight='bold')
    ax.set_title('Feature Odds Ratios for Mortality', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{output_prefix}_odds_ratios.png', dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: {output_prefix}_odds_ratios.png")
    plt.close()
    
    # Figure 4: Model Agreement Scatter
    fig, ax = plt.subplots(figsize=(8, 8))
    
    scatter = ax.scatter(y_prob_lr, y_prob_en, c=y_true, cmap='RdYlGn_r', 
                        alpha=0.7, s=100, edgecolors='black', linewidths=0.5)
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Perfect Agreement')
    ax.set_xlabel('Logistic Regression Probability', fontsize=12, fontweight='bold')
    ax.set_ylabel('Elastic Net Probability', fontsize=12, fontweight='bold')
    ax.set_title('Model Agreement: LR vs Elastic Net', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('True Class (0=Survived, 1=Deceased)', fontsize=10)
    
    # Calculate correlation
    corr = np.corrcoef(y_prob_lr, y_prob_en)[0, 1]
    ax.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax.transAxes, 
            fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_dir / f'{output_prefix}_model_agreement.png', dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: {output_prefix}_model_agreement.png")
    plt.close()


# ============================================================================
# EXPORT RESULTS
# ============================================================================
def export_results(cv_results, model, X, y, patient_ids, output_prefix='ensemble'):
    """Export all results to Excel."""
    print("\n" + "="*80)
    print("EXPORTING RESULTS")
    print("="*80)
    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Fit final model on all data
    model.fit(X, y)
    
    # Get final predictions
    final_preds = model.get_individual_predictions(X)
    
    with pd.ExcelWriter(output_dir / f'{output_prefix}_model_results.xlsx', engine='openpyxl') as writer:
        
        # Sheet 1: Summary Metrics
        summary_data = []
        for model_name, metrics in cv_results['summary'].items():
            summary_data.append({
                'Model': model_name,
                'AUROC_Mean': metrics['auc_mean'],
                'AUROC_Std': metrics['auc_std'],
                'AUROC_95CI_Low': metrics['auc_mean'] - 1.96 * metrics['auc_std'],
                'AUROC_95CI_High': metrics['auc_mean'] + 1.96 * metrics['auc_std'],
                'PRAUC_Mean': metrics['prauc_mean'],
                'PRAUC_Std': metrics['prauc_std'],
                'Brier_Mean': metrics['brier_mean'],
                'Brier_Std': metrics['brier_std']
            })
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Performance_Summary', index=False)
        
        # Sheet 2: Per-Repeat Metrics
        cv_results['repeat_metrics'].to_excel(writer, sheet_name='Per_Repeat_Metrics', index=False)
        
        # Sheet 3: All Fold Metrics
        cv_results['metrics_df'].to_excel(writer, sheet_name='All_Fold_Metrics', index=False)
        
        # Sheet 4: Model Coefficients
        coef_df = model.get_coefficients()
        coef_df.to_excel(writer, sheet_name='Coefficients_OddsRatios', index=False)
        
        # Sheet 5: Patient-Level Predictions
        predictions_df = pd.DataFrame({
            'Patient_ID': patient_ids.values,
            'True_Label': y.values,
            'Prob_LogisticRegression': final_preds['LogisticRegression'],
            'Prob_ElasticNet': final_preds['ElasticNet'],
            'Prob_Ensemble': final_preds['Ensemble'],
            'Pred_Ensemble_0.5': (final_preds['Ensemble'] >= 0.5).astype(int),
            'Correct_Prediction': ((final_preds['Ensemble'] >= 0.5).astype(int) == y.values).astype(int)
        })
        predictions_df.to_excel(writer, sheet_name='Patient_Predictions', index=False)
        
        # Sheet 6: Model Configuration
        config_df = pd.DataFrame({
            'Parameter': [
                'Ensemble_Weights',
                'LR_Regularization',
                'LR_C',
                'EN_L1_Ratio',
                'EN_C',
                'CV_Splits',
                'CV_Repeats',
                'N_Samples',
                'N_Events',
                'N_Features',
                'Features'
            ],
            'Value': [
                str(model.weights),
                'L2 (Ridge)',
                '1.0',
                '0.5',
                '1.0',
                '5',
                '10',
                len(X),
                int(y.sum()),
                len(X.columns),
                ', '.join(X.columns.tolist())
            ]
        })
        config_df.to_excel(writer, sheet_name='Model_Configuration', index=False)
    
    print(f"   ✓ Saved: {output_prefix}_model_results.xlsx")
    
    # Save the trained model
    model_data = {
        'model': model,
        'feature_names': X.columns.tolist(),
        'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'n_samples': len(X),
        'n_events': int(y.sum()),
        'cv_results': cv_results['summary']
    }
    joblib.dump(model_data, output_dir / f'{output_prefix}_trained_model.joblib')
    print(f"   ✓ Saved: {output_prefix}_trained_model.joblib")


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """Main execution function."""
    print("\n" + "="*80)
    print("FINAL ENSEMBLE MODEL: MORTALITY PREDICTION")
    print("Logistic Regression (L2) + Elastic Net")
    print("="*80)
    print(f"Execution started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Configuration
    DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "1.19.26 BME and Clinical - 6 Features.csv"
    OUTPUT_PREFIX = "ensemble"
    
    # Load data
    X, y, patient_ids, df_full = load_and_preprocess_data(DATA_FILE)
    
    # Initialize ensemble model (equal weighting)
    ensemble = LinearEnsembleModel(weights={'LogisticRegression': 0.5, 'ElasticNet': 0.5})
    
    # Cross-validation evaluation
    cv_results = evaluate_ensemble_cv(ensemble, X, y, n_splits=5, n_repeats=10)
    
    # Create visualizations
    create_visualizations(cv_results, ensemble, X, y, output_prefix=OUTPUT_PREFIX)
    
    # Export results
    export_results(cv_results, ensemble, X, y, patient_ids, output_prefix=OUTPUT_PREFIX)
    
    # Final Summary
    print("\n" + "="*80)
    print("✅ ENSEMBLE MODEL ANALYSIS COMPLETE")
    print("="*80)
    
    print("\n📊 FINAL PERFORMANCE (5-fold CV × 10 repeats):")
    print("-"*50)
    for model_name, metrics in cv_results['summary'].items():
        marker = "★★★" if model_name == 'ENSEMBLE' else "   "
        print(f"{marker} {model_name}:")
        print(f"       AUROC: {metrics['auc_mean']:.3f} ± {metrics['auc_std']:.3f}")
    
    print("\n📁 Generated Files:")
    print(f"   • {OUTPUT_PREFIX}_model_results.xlsx - Comprehensive results")
    print(f"   • {OUTPUT_PREFIX}_trained_model.joblib - Trained model for deployment")
    print(f"   • {OUTPUT_PREFIX}_ROC_PR_curves.png - ROC and PR curves")
    print(f"   • {OUTPUT_PREFIX}_calibration_curves.png - Calibration analysis")
    print(f"   • {OUTPUT_PREFIX}_odds_ratios.png - Feature coefficients")
    print(f"   • {OUTPUT_PREFIX}_model_agreement.png - Model agreement scatter")
    
    print("\n💡 Model Usage:")
    print("   # Load trained model")
    print("   import joblib")
    print("   model_data = joblib.load('ensemble_trained_model.joblib')")
    print("   model = model_data['model']")
    print("   # Predict on new data")
    print("   proba = model.predict_proba(new_X)[:, 1]")
    
    print("\n" + "="*80)
    
    return ensemble, cv_results


if __name__ == "__main__":
    ensemble_model, results = main()

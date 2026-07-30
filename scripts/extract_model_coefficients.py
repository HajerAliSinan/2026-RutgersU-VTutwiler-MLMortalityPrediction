#!/usr/bin/env python3
"""
Extract Model Coefficients for HTML Calculator
===============================================
Extracts coefficients, intercepts, and scaler parameters from the trained
ensemble model for use in the JavaScript calculator.
"""

import joblib
import json
import numpy as np
from pathlib import Path

# Import the model class so pickle can find it
from final_ensemble_model import LinearEnsembleModel

# Load the trained model
print("Loading trained model...")
model_data = joblib.load(Path(__file__).resolve().parents[1] / 'outputs' / 'ensemble_trained_model.joblib')
model = model_data['model']

print(f"Model loaded successfully!")
print(f"Features: {model_data['feature_names']}")
print(f"Training date: {model_data['training_date']}")

# Extract Logistic Regression (L2) parameters
lr_pipeline = model.lr_pipeline
lr_scaler = lr_pipeline.named_steps['scaler']
lr_clf = lr_pipeline.named_steps['clf']

print("\n" + "="*60)
print("LOGISTIC REGRESSION (L2) PARAMETERS")
print("="*60)
print(f"Coefficients: {lr_clf.coef_[0]}")
print(f"Intercept: {lr_clf.intercept_[0]}")
print(f"Scaler Mean: {lr_scaler.mean_}")
print(f"Scaler Std: {lr_scaler.scale_}")

# Extract Elastic Net parameters
en_pipeline = model.en_pipeline
en_scaler = en_pipeline.named_steps['scaler']
en_clf = en_pipeline.named_steps['clf']

print("\n" + "="*60)
print("ELASTIC NET PARAMETERS")
print("="*60)
print(f"Coefficients: {en_clf.coef_[0]}")
print(f"Intercept: {en_clf.intercept_[0]}")
print(f"Scaler Mean: {en_scaler.mean_}")
print(f"Scaler Std: {en_scaler.scale_}")

# Create JavaScript-ready output
js_params = {
    'feature_names': model_data['feature_names'],
    'logistic_regression': {
        'coefficients': lr_clf.coef_[0].tolist(),
        'intercept': float(lr_clf.intercept_[0]),
        'scaler_mean': lr_scaler.mean_.tolist(),
        'scaler_std': lr_scaler.scale_.tolist()
    },
    'elastic_net': {
        'coefficients': en_clf.coef_[0].tolist(),
        'intercept': float(en_clf.intercept_[0]),
        'scaler_mean': en_scaler.mean_.tolist(),
        'scaler_std': en_scaler.scale_.tolist()
    }
}

# Save as JSON for reference
with open(Path(__file__).resolve().parents[1] / 'calculator' / 'model_coefficients.json', 'w') as f:
    json.dump(js_params, f, indent=2)

print("\n" + "="*60)
print("JAVASCRIPT-READY OUTPUT")
print("="*60)

# Generate JavaScript code
print("\n// Feature names and order")
print(f"const featureNames = {json.dumps(js_params['feature_names'])};")

print("\n// Logistic Regression (L2) parameters")
print(f"const lr_coef = {json.dumps(js_params['logistic_regression']['coefficients'])};")
print(f"const lr_intercept = {js_params['logistic_regression']['intercept']};")
print(f"const lr_mean = {json.dumps(js_params['logistic_regression']['scaler_mean'])};")
print(f"const lr_std = {json.dumps(js_params['logistic_regression']['scaler_std'])};")

print("\n// Elastic Net parameters")
print(f"const en_coef = {json.dumps(js_params['elastic_net']['coefficients'])};")
print(f"const en_intercept = {js_params['elastic_net']['intercept']};")
print(f"const en_mean = {json.dumps(js_params['elastic_net']['scaler_mean'])};")
print(f"const en_std = {json.dumps(js_params['elastic_net']['scaler_std'])};")

print("\n✅ Coefficients saved to model_coefficients.json")
print("✅ Copy the JavaScript code above into your HTML file")

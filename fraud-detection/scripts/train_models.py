import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Ensure project root is importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_processing import prepare_fraud_dataset, stratified_split, apply_smote
from src.modeling import train_logistic_regression, train_random_forest, evaluate_model

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

fraud_path = os.path.join(RAW_DIR, "Fraud_Data.csv")
ip_map_path = os.path.join(RAW_DIR, "IpAddress_to_Country.csv")

if not os.path.exists(fraud_path):
    print("Error: Missing Fraud_Data.csv in", RAW_DIR)
    print("Please place the following files:")
    print(" - Fraud_Data.csv")
    print(" - IpAddress_to_Country.csv (optional but recommended)")
    print("Tip: Ensure exact filenames and CSV format.")
    raise SystemExit(1)

fraud_df = pd.read_csv(fraud_path)
ip_df = pd.read_csv(ip_map_path) if os.path.exists(ip_map_path) else None
X, y, preprocessor = prepare_fraud_dataset(fraud_df, ip_df)

X_train, X_test, y_train, y_test = stratified_split(X, y)

# Explicitly preprocess features before fitting models.

# Report class distribution before SMOTE (training only)
print("Train class distribution before SMOTE:", y_train.value_counts().to_dict())

# Fit models (with SMOTE on training only for RF example)
X_train_enc = preprocessor.fit_transform(X_train)
X_test_enc = preprocessor.transform(X_test)

log_model = train_logistic_regression(X_train_enc, y_train)
log_metrics = evaluate_model(log_model, X_test_enc, y_test)

X_res, y_res = apply_smote(X_train_enc, y_train)
# Report class distribution after SMOTE (training only)
print("Train class distribution after SMOTE:", y_res.value_counts().to_dict())

rf_model = train_random_forest(X_res, y_res)
rf_metrics = evaluate_model(rf_model, X_test_enc, y_test)

print("Logistic Regression:", log_metrics)
print("Random Forest:", rf_metrics)

joblib.dump(log_model, os.path.join(MODELS_DIR, "fraud_logreg.joblib"))
joblib.dump(rf_model, os.path.join(MODELS_DIR, "fraud_random_forest.joblib"))

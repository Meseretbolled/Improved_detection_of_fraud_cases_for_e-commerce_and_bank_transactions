import os
import sys
import joblib
import pandas as pd

# Ensure project root is importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.explainability import feature_importance, shap_summary
from src.data_processing import prepare_fraud_dataset

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

fraud_path = os.path.join(RAW_DIR, "Fraud_Data.csv")
ip_map_path = os.path.join(RAW_DIR, "IpAddress_to_Country.csv")

model_path = os.path.join(MODELS_DIR, "fraud_random_forest.joblib")
if not os.path.exists(model_path):
    raise FileNotFoundError("Train and save a Random Forest model first.")

model = joblib.load(model_path)
fraud_df = pd.read_csv(fraud_path)
ip_df = pd.read_csv(ip_map_path) if os.path.exists(ip_map_path) else None
X, y, preprocessor = prepare_fraud_dataset(fraud_df, ip_df)
X_enc = preprocessor.fit_transform(X)

fi = feature_importance(model)
print("Top feature importances (by index):")
print(sorted(fi.items(), key=lambda kv: kv[1], reverse=True)[:10])

shap_vals = shap_summary(model, X_enc)
print("Generated SHAP values.")

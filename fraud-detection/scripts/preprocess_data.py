import os
import sys
import pandas as pd
# Ensure project root is importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_processing import (
    load_fraud_data,
    load_creditcard_data,
    clean_fraud_data,
    clean_creditcard_data,
    map_ip_to_country,
    feature_engineer_fraud,
)

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

fraud_path = os.path.join(RAW_DIR, "Fraud_Data.csv")
ip_map_path = os.path.join(RAW_DIR, "IpAddress_to_Country.csv")
credit_path = os.path.join(RAW_DIR, "creditcard.csv")

if os.path.exists(fraud_path):
    fraud_df = load_fraud_data(fraud_path)
    fraud_df = clean_fraud_data(fraud_df)
    if os.path.exists(ip_map_path):
        ip_df = pd.read_csv(ip_map_path)
        fraud_df = map_ip_to_country(fraud_df, ip_df)
    fraud_df = feature_engineer_fraud(fraud_df)
    fraud_df.to_csv(os.path.join(PROCESSED_DIR, "Fraud_Data_processed.csv"), index=False)
    print("Saved processed fraud data.")
else:
    print("Error: Fraud_Data.csv not found in", RAW_DIR)
    print("Please place the following files:")
    print(" - Fraud_Data.csv")
    print(" - IpAddress_to_Country.csv (optional but recommended)")

if os.path.exists(credit_path):
    credit_df = load_creditcard_data(credit_path)
    credit_df = clean_creditcard_data(credit_df)
    credit_df.to_csv(os.path.join(PROCESSED_DIR, "creditcard_processed.csv"), index=False)
    print("Saved processed creditcard data.")
else:
    print("Error: creditcard.csv not found in", RAW_DIR)
    print("Please place creditcard.csv into", RAW_DIR)

import os
import numpy as np
import pandas as pd
import ipaddress
from typing import Tuple, List, Optional, Dict

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE


def load_fraud_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    df = pd.read_csv(path)
    return df


def load_creditcard_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    df = pd.read_csv(path)
    return df


def clean_fraud_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()
    if "signup_time" in df.columns:
        df["signup_time"] = pd.to_datetime(df["signup_time"], errors="coerce")
    if "purchase_time" in df.columns:
        df["purchase_time"] = pd.to_datetime(df["purchase_time"], errors="coerce")
    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
    if "purchase_value" in df.columns:
        df["purchase_value"] = pd.to_numeric(df["purchase_value"], errors="coerce")
    df = df.dropna(subset=["signup_time", "purchase_time"]) 
    return df


def clean_creditcard_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()
    df = df.dropna()
    for col in df.columns:
        if col.startswith("V") or col in ("Time", "Amount"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    return df


def ip_to_int(ip: str) -> Optional[int]:
    try:
        return int(ipaddress.ip_address(ip))
    except Exception:
        return None


def add_ip_int(df: pd.DataFrame, ip_col: str = "ip_address") -> pd.DataFrame:
    df = df.copy()
    if ip_col in df.columns:
        df["ip_int"] = df[ip_col].apply(ip_to_int)
    else:
        df["ip_int"] = np.nan
    return df


def map_ip_to_country(df: pd.DataFrame, ip_ranges_df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_ip_int(df)
    ipr = ip_ranges_df.copy()
    ipr["lower_bound_ip_address"] = pd.to_numeric(ipr["lower_bound_ip_address"], errors="coerce")
    ipr["upper_bound_ip_address"] = pd.to_numeric(ipr["upper_bound_ip_address"], errors="coerce")
    ipr = ipr.dropna().sort_values("lower_bound_ip_address").reset_index(drop=True)

    if df.shape[0] == 0 or ipr.shape[0] == 0:
        df["country"] = "Unknown"
        return df

    lower_vals = ipr["lower_bound_ip_address"].values
    idx = np.searchsorted(lower_vals, df["ip_int"].fillna(0).values, side="right") - 1
    idx = np.clip(idx, 0, len(ipr) - 1)
    candidates = ipr.iloc[idx]
    mask = df["ip_int"].fillna(-1).values <= candidates["upper_bound_ip_address"].values
    df["country"] = np.where(mask, candidates["country"].values, "Unknown")
    return df


def engineer_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_of_day"] = df["purchase_time"].dt.hour
    df["day_of_week"] = df["purchase_time"].dt.dayofweek
    df["time_since_signup"] = (df["purchase_time"] - df["signup_time"]).dt.total_seconds() / 3600.0
    return df


def engineer_frequency_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "user_id" in df.columns:
        user_counts = df.groupby("user_id")["purchase_time"].transform("count")
        df["transactions_per_user"] = user_counts
    else:
        df["transactions_per_user"] = 1
    return df


def feature_engineer_fraud(df: pd.DataFrame) -> pd.DataFrame:
    df = engineer_time_features(df)
    df = engineer_frequency_features(df)
    return df


def prepare_fraud_dataset(df: pd.DataFrame, ip_ranges_df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.Series, ColumnTransformer]:
    df = clean_fraud_data(df)
    if ip_ranges_df is not None:
        df = map_ip_to_country(df, ip_ranges_df)
    df = feature_engineer_fraud(df)

    target = df["class"] if "class" in df.columns else pd.Series(np.zeros(len(df)))

    cat_cols = [c for c in ["source", "browser", "sex", "country", "device_id"] if c in df.columns]
    num_cols = [c for c in ["age", "purchase_value", "hour_of_day", "day_of_week", "time_since_signup", "transactions_per_user"] if c in df.columns]

    X = df[cat_cols + num_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("numerical", StandardScaler(), num_cols),
        ]
    )
    return X, target, preprocessor


def stratified_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def apply_smote(X_train, y_train, random_state: int = 42):
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    return X_res, y_res


def class_distribution(y: pd.Series) -> Dict[int, int]:
    return y.value_counts().to_dict()

import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_of_day"] = df["purchase_time"].dt.hour
    df["day_of_week"] = df["purchase_time"].dt.dayofweek
    df["time_since_signup"] = (df["purchase_time"] - df["signup_time"]).dt.total_seconds() / 3600.0
    return df


def add_user_frequency(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "user_id" in df.columns:
        df["transactions_per_user"] = df.groupby("user_id")["purchase_time"].transform("count")
    else:
        df["transactions_per_user"] = 1
    return df


def build_fraud_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_time_features(df)
    df = add_user_frequency(df)
    return df

"""
data_preprocessing.py
---------------------
Data loading, cleaning, and preprocessing pipeline for customer churn prediction.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import logging
import yaml
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load project configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_data(filepath: str) -> pd.DataFrame:
    """Load the raw dataset from a CSV file."""
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Dataset shape: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw data:
    - Fix TotalCharges (spaces -> NaN -> impute with median)
    - Drop customerID column
    - Strip whitespace from string columns
    """
    logger.info("Cleaning data...")

    # Convert TotalCharges to numeric (some rows contain spaces)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Impute missing TotalCharges with median
    median_total_charges = df["TotalCharges"].median()
    df["TotalCharges"].fillna(median_total_charges, inplace=True)

    # Drop customerID (non-predictive identifier)
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    # Strip whitespace from string columns
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    logger.info(f"Cleaned dataset shape: {df.shape}")
    logger.info(f"Missing values after cleaning: {df.isnull().sum().sum()}")
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features:
    - Binary columns: Label encoding (Yes/No -> 1/0)
    - Multi-class columns: One-hot encoding
    """
    logger.info("Encoding categorical features...")

    # Binary target encoding
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Binary categorical features
    binary_cols = [
        "gender", "Partner", "Dependents", "PhoneService",
        "PaperlessBilling", "MultipleLines"
    ]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0, "Male": 1, "Female": 0})

    # Multi-class categorical features — one-hot encode
    multi_cols = [
        "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaymentMethod"
    ]
    df = pd.get_dummies(df, columns=[c for c in multi_cols if c in df.columns], drop_first=False)

    logger.info(f"Shape after encoding: {df.shape}")
    return df


def split_data(df: pd.DataFrame, target: str = "Churn", test_size: float = 0.2, random_state: int = 42):
    """Split dataset into train and test sets."""
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    logger.info(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    logger.info(f"Churn rate (train): {y_train.mean():.2%} | Churn rate (test): {y_test.mean():.2%}")
    return X_train, X_test, y_train, y_test


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame, numeric_cols: list):
    """Apply StandardScaler to numeric features."""
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    return X_train, X_test, scaler


def preprocess_pipeline(raw_filepath: str, output_dir: str = "data/processed"):
    """
    Full preprocessing pipeline:
    1. Load raw data
    2. Clean data
    3. Encode features
    4. Split into train/test
    5. Scale numeric features
    6. Save processed files
    """
    os.makedirs(output_dir, exist_ok=True)

    df = load_data(raw_filepath)
    df = clean_data(df)
    df = encode_features(df)

    X_train, X_test, y_train, y_test = split_data(df)

    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    X_train, X_test, scaler = scale_features(X_train, X_test, numeric_cols)

    # Save to disk
    X_train.to_csv(f"{output_dir}/X_train.csv", index=False)
    X_test.to_csv(f"{output_dir}/X_test.csv", index=False)
    y_train.to_csv(f"{output_dir}/y_train.csv", index=False)
    y_test.to_csv(f"{output_dir}/y_test.csv", index=False)

    logger.info(f"Processed data saved to {output_dir}/")
    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":
    preprocess_pipeline("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

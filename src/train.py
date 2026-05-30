"""
train.py
--------
Model training pipeline for customer churn prediction.
Supports XGBoost with optional Optuna hyperparameter tuning and MLflow tracking.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
import mlflow
import mlflow.xgboost
import joblib
import logging
import argparse
import os
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from imblearn.over_sampling import SMOTE

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Default hyperparameters
# ─────────────────────────────────────────────
DEFAULT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "scale_pos_weight": 3,  # Handles class imbalance
    "use_label_encoder": False,
    "eval_metric": "auc",
    "random_state": 42,
    "n_jobs": -1,
}


def load_processed_data(data_dir: str = "data/processed"):
    """Load processed training and test data."""
    X_train = pd.read_csv(f"{data_dir}/X_train.csv")
    X_test = pd.read_csv(f"{data_dir}/X_test.csv")
    y_train = pd.read_csv(f"{data_dir}/y_train.csv").squeeze()
    y_test = pd.read_csv(f"{data_dir}/y_test.csv").squeeze()
    logger.info(f"Loaded data — Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train, random_state: int = 42):
    """Apply SMOTE to handle class imbalance."""
    logger.info(f"Applying SMOTE. Before: {y_train.value_counts().to_dict()}")
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    logger.info(f"After SMOTE: {pd.Series(y_res).value_counts().to_dict()}")
    return X_res, y_res


def objective(trial, X_train, y_train, cv_folds: int = 5):
    """Optuna objective function for hyperparameter optimization."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "scale_pos_weight": trial.suggest_int("scale_pos_weight", 1, 5),
        "use_label_encoder": False,
        "eval_metric": "auc",
        "random_state": 42,
        "n_jobs": -1,
    }
    model = xgb.XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    return scores.mean()


def tune_hyperparameters(X_train, y_train, n_trials: int = 100):
    """Run Optuna hyperparameter search."""
    logger.info(f"Starting Optuna search with {n_trials} trials...")
    study = optuna.create_study(direction="maximize", study_name="churn_xgb")
    study.optimize(lambda trial: objective(trial, X_train, y_train), n_trials=n_trials, show_progress_bar=True)
    logger.info(f"Best ROC-AUC: {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")
    return study.best_params


def train_model(X_train, y_train, params: dict = None):
    """Train XGBoost model with given parameters."""
    if params is None:
        params = DEFAULT_PARAMS
    logger.info("Training XGBoost model...")
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, verbose=False)
    logger.info("Training complete.")
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model and return metrics dictionary."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_prob),
    }

    logger.info("\n" + "=" * 50)
    logger.info(f"ROC-AUC Score: {metrics['roc_auc']:.4f}")
    logger.info("\nClassification Report:")
    logger.info("\n" + classification_report(y_test, y_pred))
    logger.info("\nConfusion Matrix:")
    logger.info("\n" + str(confusion_matrix(y_test, y_pred)))

    return metrics


def save_model(model, path: str = "models/xgboost_churn_model.pkl"):
    """Serialize and save the trained model."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    logger.info(f"Model saved to {path}")


def run_training(tune: bool = False, n_trials: int = 100, use_smote: bool = True):
    """
    Full training workflow:
    1. Load data
    2. Optionally apply SMOTE
    3. Optionally tune hyperparameters
    4. Train model
    5. Evaluate
    6. Save model + log to MLflow
    """
    X_train, X_test, y_train, y_test = load_processed_data()

    if use_smote:
        X_train, y_train = apply_smote(X_train, y_train)

    params = DEFAULT_PARAMS.copy()
    if tune:
        best_params = tune_hyperparameters(X_train, y_train, n_trials=n_trials)
        params.update(best_params)

    mlflow.set_experiment("customer-churn-prediction")
    with mlflow.start_run():
        mlflow.log_params(params)

        model = train_model(X_train, y_train, params)
        metrics = evaluate_model(model, X_test, y_test)

        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, "xgboost_model")

        save_model(model)
        logger.info(f"Run logged to MLflow. ROC-AUC: {metrics['roc_auc']:.4f}")

    return model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train churn prediction model")
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning")
    parser.add_argument("--n_trials", type=int, default=100, help="Number of Optuna trials")
    parser.add_argument("--no_smote", action="store_true", help="Disable SMOTE oversampling")
    args = parser.parse_args()

    run_training(tune=args.tune, n_trials=args.n_trials, use_smote=not args.no_smote)

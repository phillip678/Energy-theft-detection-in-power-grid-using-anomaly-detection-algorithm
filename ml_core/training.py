from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from django.conf import settings
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from tensorflow import keras
from tensorflow.keras import layers

TARGET_COLUMN = "FLAG"  # label column in the CSV (0 = normal, 1 = theft)
ID_COLUMN = "CONS_NO"   # customer identifier in the CSV

# Feature names used throughout the project (including the prediction form)
FEATURE_COLUMNS: List[str] = [
    "avg_daily_kwh",
    "max_daily_kwh",
    "min_daily_kwh",
    "std_daily_kwh",
    "weekend_avg_kwh",
    "night_avg_kwh",
    "day_avg_kwh",
]


@dataclass
class DatasetSplits:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray


def _ensure_model_dir() -> Path:
    model_dir = Path(settings.MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


def load_and_preprocess() -> Tuple[DatasetSplits, ColumnTransformer]:
    csv_path = Path(settings.DATASET_PATH)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    # The supplied dataset is a wide time-series per customer:
    # many date columns + CONS_NO (id) + FLAG (label).
    # We aggregate the daily readings into summary statistics that match FEATURE_COLUMNS.
    raw = pd.read_csv(csv_path)

    if TARGET_COLUMN not in raw.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    # Identify date-like columns (all non-id, non-label columns)
    value_cols = [c for c in raw.columns if c not in (TARGET_COLUMN, ID_COLUMN)]
    if not value_cols:
        raise ValueError("No consumption columns found in dataset.")

    # Coerce to numeric, errors to NaN
    values = raw[value_cols].apply(pd.to_numeric, errors="coerce")

    # Weekend detection from header strings
    dates = pd.to_datetime(value_cols, errors="coerce", format="%m/%d/%Y")
    weekend_cols = [
        col for col, d in zip(value_cols, dates) if not pd.isna(d) and d.weekday() >= 5
    ]

    avg_daily = values.mean(axis=1)
    max_daily = values.max(axis=1)
    min_daily = values.min(axis=1)
    std_daily = values.std(axis=1).fillna(0.0)

    if weekend_cols:
        weekend_avg = values[weekend_cols].mean(axis=1).fillna(avg_daily)
    else:
        weekend_avg = avg_daily

    # For this dataset we only have daily totals; we approximate
    # night/day averages as splits of the daily average to keep
    # the interface with the prediction form consistent.
    night_avg = avg_daily * 0.4
    day_avg = avg_daily * 0.6

    df = pd.DataFrame(
        {
            "avg_daily_kwh": avg_daily,
            "max_daily_kwh": max_daily,
            "min_daily_kwh": min_daily,
            "std_daily_kwh": std_daily,
            "weekend_avg_kwh": weekend_avg,
            "night_avg_kwh": night_avg,
            "day_avg_kwh": day_avg,
            TARGET_COLUMN: raw[TARGET_COLUMN].astype(int),
        }
    )

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int).values

    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    X_processed = preprocessor.fit_transform(X)
    X_processed = X_processed.astype(np.float32)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_processed, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    splits = DatasetSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )
    return splits, preprocessor


def _build_cnn_model(input_length: int, filters: int = 32, dense_units: int = 64, dropout: float = 0.3) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_length, 1)),
            layers.Conv1D(filters=filters, kernel_size=3, activation="relu", padding="same"),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(filters=filters * 2, kernel_size=3, activation="relu", padding="same"),
            layers.GlobalMaxPooling1D(),
            layers.Dense(dense_units, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn(splits: DatasetSplits) -> Tuple[keras.Model, Dict[str, Any]]:
    X_train, X_val, X_test = splits.X_train, splits.X_val, splits.X_test
    y_train, y_val, y_test = splits.y_train, splits.y_val, splits.y_test

    # reshape to (samples, timesteps, channels)
    input_length = X_train.shape[1]
    X_train_cnn = X_train.reshape((-1, input_length, 1))
    X_val_cnn = X_val.reshape((-1, input_length, 1))
    X_test_cnn = X_test.reshape((-1, input_length, 1))

    configs = [
        {"filters": 32, "dense_units": 64, "dropout": 0.3},
        {"filters": 64, "dense_units": 128, "dropout": 0.5},
    ]

    best_val_f1 = -1.0
    best_model: keras.Model | None = None
    best_config: Dict[str, Any] = {}

    for cfg in configs:
        model = _build_cnn_model(input_length, **cfg)
        history = model.fit(
            X_train_cnn,
            y_train,
            epochs=20,
            batch_size=32,
            validation_data=(X_val_cnn, y_val),
            verbose=0,
        )
        val_pred_probs = model.predict(X_val_cnn, verbose=0).ravel()
        val_preds = (val_pred_probs >= 0.5).astype(int)
        f1 = f1_score(y_val, val_preds)
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_model = model
            best_config = {
                "config": cfg,
                "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
            }

    assert best_model is not None

    test_probs = best_model.predict(X_test_cnn, verbose=0).ravel()
    test_preds = (test_probs >= 0.5).astype(int)

    metrics = _compute_metrics(y_test, test_preds, test_probs)
    best_config["test_metrics"] = metrics

    model_dir = _ensure_model_dir()
    best_model.save(model_dir / "cnn_model.keras")

    return best_model, best_config


def train_random_forest(splits: DatasetSplits) -> Tuple[RandomForestClassifier, Dict[str, Any]]:
    X_train, X_val, X_test = splits.X_train, splits.X_val, splits.X_test
    y_train, y_val, y_test = splits.y_train, splits.y_val, splits.y_test

    configs = [
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 200, "max_depth": 10},
        {"n_estimators": 300, "max_depth": 20},
    ]

    best_val_f1 = -1.0
    best_model: RandomForestClassifier | None = None
    best_cfg: Dict[str, Any] = {}

    for cfg in configs:
        model = RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)
        f1 = f1_score(y_val, val_preds)
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_model = model
            best_cfg = cfg

    assert best_model is not None
    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)
    metrics = _compute_metrics(y_test, test_preds, test_probs)

    model_dir = _ensure_model_dir()
    joblib.dump(best_model, model_dir / "rf_model.joblib")

    return best_model, {"config": best_cfg, "test_metrics": metrics}


def train_knn(splits: DatasetSplits) -> Tuple[KNeighborsClassifier, Dict[str, Any]]:
    X_train, X_val, X_test = splits.X_train, splits.X_val, splits.X_test
    y_train, y_val, y_test = splits.y_train, splits.y_val, splits.y_test

    neighbors_options = [3, 5, 7]

    best_val_f1 = -1.0
    best_model: KNeighborsClassifier | None = None
    best_k = 5

    for k in neighbors_options:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)
        f1 = f1_score(y_val, val_preds)
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_model = model
            best_k = k

    assert best_model is not None
    test_probs = best_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)
    metrics = _compute_metrics(y_test, test_preds, test_probs)

    model_dir = _ensure_model_dir()
    joblib.dump(best_model, model_dir / "knn_model.joblib")

    return best_model, {"k": best_k, "test_metrics": metrics}


def train_logistic_regression_baseline(splits: DatasetSplits) -> Tuple[LogisticRegression, Dict[str, Any]]:
    X_train, X_val, X_test = splits.X_train, splits.X_val, splits.X_test
    y_train, y_val, y_test = splits.y_train, splits.y_val, splits.y_test

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    val_probs = model.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)

    _ = f1_score(y_val, val_preds)

    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)
    metrics = _compute_metrics(y_test, test_preds, test_probs)

    model_dir = _ensure_model_dir()
    joblib.dump(model, model_dir / "logreg_baseline.joblib")

    return model, {"test_metrics": metrics}


def build_and_save_hybrid_ensemble(
    splits: DatasetSplits,
    cnn_model: keras.Model,
    rf_model: RandomForestClassifier,
    knn_model: KNeighborsClassifier,
) -> Dict[str, Any]:
    X_test = splits.X_test
    y_test = splits.y_test

    input_length = X_test.shape[1]
    X_test_cnn = X_test.reshape((-1, input_length, 1))

    cnn_probs = cnn_model.predict(X_test_cnn, verbose=0).ravel()
    rf_probs = rf_model.predict_proba(X_test)[:, 1]
    knn_probs = knn_model.predict_proba(X_test)[:, 1]

    hybrid_probs = (cnn_probs + rf_probs + knn_probs) / 3.0
    hybrid_preds = (hybrid_probs >= 0.5).astype(int)

    metrics = _compute_metrics(y_test, hybrid_preds, hybrid_probs)

    model_dir = _ensure_model_dir()
    hybrid_meta = {
        "weights": {"cnn": 1.0, "rf": 1.0, "knn": 1.0},
        "test_metrics": metrics,
    }
    joblib.dump(hybrid_meta, model_dir / "hybrid_meta.joblib")

    return hybrid_meta


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def run_full_training_pipeline() -> Dict[str, Any]:
    splits, preprocessor = load_and_preprocess()
    model_dir = _ensure_model_dir()

    joblib.dump(preprocessor, model_dir / "preprocessor.joblib")

    cnn_model, cnn_info = train_cnn(splits)
    rf_model, rf_info = train_random_forest(splits)
    knn_model, knn_info = train_knn(splits)
    logreg_model, logreg_info = train_logistic_regression_baseline(splits)

    hybrid_info = build_and_save_hybrid_ensemble(
        splits=splits,
        cnn_model=cnn_model,
        rf_model=rf_model,
        knn_model=knn_model,
    )

    metrics_report = {
        "cnn": cnn_info.get("test_metrics", {}),
        "random_forest": rf_info.get("test_metrics", {}),
        "knn": knn_info.get("test_metrics", {}),
        "logistic_regression_baseline": logreg_info.get("test_metrics", {}),
        "hybrid_ensemble": hybrid_info.get("test_metrics", {}),
    }

    import json

    with (model_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2)

    return metrics_report


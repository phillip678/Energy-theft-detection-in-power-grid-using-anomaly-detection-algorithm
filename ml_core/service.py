from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from django.conf import settings
from tensorflow import keras

_MODELS_LOADED = False
_PREPROCESSOR = None
_CNN_MODEL = None
_RF_MODEL = None
_KNN_MODEL = None
_HYBRID_META: Dict[str, Any] | None = None


def _load_models_if_needed() -> None:
    global _MODELS_LOADED, _PREPROCESSOR, _CNN_MODEL, _RF_MODEL, _KNN_MODEL, _HYBRID_META
    if _MODELS_LOADED:
        return

    model_dir = Path(settings.MODEL_DIR)
    _PREPROCESSOR = joblib.load(model_dir / "preprocessor.joblib")
    _CNN_MODEL = keras.models.load_model(model_dir / "cnn_model.keras")
    _RF_MODEL = joblib.load(model_dir / "rf_model.joblib")
    _KNN_MODEL = joblib.load(model_dir / "knn_model.joblib")
    _HYBRID_META = joblib.load(model_dir / "hybrid_meta.joblib")

    _MODELS_LOADED = True


def predict_hybrid(feature_row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict theft probability using the hybrid (CNN + RandomForest + KNN) ensemble.

    feature_row: dict mapping feature names to values (same features used in training).
    """
    _load_models_if_needed()

    from ml_core import training

    ordered_features = [feature_row.get(col, 0.0) for col in training.FEATURE_COLUMNS]

    # Build a single-row DataFrame matching the columns the ColumnTransformer was fitted on
    X_df = pd.DataFrame([ordered_features], columns=training.FEATURE_COLUMNS)
    X_processed = _PREPROCESSOR.transform(X_df)
    X_processed = X_processed.astype(np.float32)

    input_length = X_processed.shape[1]
    X_cnn = X_processed.reshape((-1, input_length, 1))

    cnn_probs = _CNN_MODEL.predict(X_cnn, verbose=0).ravel()
    rf_probs = _RF_MODEL.predict_proba(X_processed)[:, 1]
    knn_probs = _KNN_MODEL.predict_proba(X_processed)[:, 1]

    hybrid_probs = (cnn_probs + rf_probs + knn_probs) / 3.0
    prob = float(hybrid_probs[0])
    label = int(prob >= 0.5)

    return {
        "probability_theft": prob,
        "is_theft": label,
        "components": {
            "cnn": float(cnn_probs[0]),
            "random_forest": float(rf_probs[0]),
            "knn": float(knn_probs[0]),
        },
    }

